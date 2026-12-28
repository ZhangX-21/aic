"""Standalone two-warp MLA reduction on SM100."""
import os

import torch

from .mla_decode import BIND_DECLINED, ColdCapture
from aic.core.implementations import implementations
from aic.targets.nvgpu.linalg import read_linalg
from aic.targets.nvgpu.sm100.mla_combine import bind_local_combine  # noqa: F401
from aic.problems.mla.combine import MlaCombineProblem
from aic.importer.attention import import_combine


class CombineLocal:
    """One instance per stream. Warm each tile count and batch before capture."""

    def __init__(self):
        self.stream = torch.cuda.current_stream()
        self.cache = {}
        if torch.cuda.get_device_capability() != (10, 0):
            raise ValueError("MLA combine requires SM100")

    def __call__(self, partial, maximum, sums, sink, nt):
        return self._run(*self._bind(partial, maximum, sums, sink, nt))

    def try_combine(self, *args):
        """Return None only when preflight declines the model call."""
        try:
            bound = self._bind(*args)
        except BIND_DECLINED:
            return None
        return self._run(*bound)

    def _bind(self, partial, maximum, sums, sink, nt):
        if torch.cuda.current_stream() != self.stream or partial.ndim != 4 or type(nt) is not int:
            raise ValueError("invalid stream, partial rank or tile count")
        bs = partial.size(0)
        problem = MlaCombineProblem(bs, nt)
        args = [partial, maximum, sums, sink]
        stats = (bs, nt, problem.heads)
        for v, shape in zip(args, ((*stats, problem.width), stats, stats, (problem.heads,))):
            if (v.device != self.stream.device or v.dtype != torch.float32 or v.layout != torch.strided
                    or v.is_neg() or v.shape != shape or not v.is_contiguous()
                    or not v.data_ptr() or v.data_ptr() % 16):
                raise ValueError("expected dense aligned FP32 inputs on launch device")
        if problem not in self.cache:
            if torch.cuda.is_current_stream_capturing():
                raise ColdCapture("warm MLA combine before graph capture")
            source = import_combine(bs, nt, regions=os.getenv("AIC_COMPUTE_REGIONS") == "1", direct=True)
            launch = implementations.bind("mla_combine", backend="nvgpu", route="kernel", exact=True,
                                          program=read_linalg(source), problem=problem)
            if launch is None:
                raise ValueError("unsupported local MLA combination")
            self.cache[problem] = launch
        return self.cache[problem], problem, args

    @staticmethod
    def _run(launch, problem, args):
        out = args[0].new_empty((args[0].size(0), problem.heads, problem.width), dtype=torch.bfloat16)
        launch([*args, out])
        return out
