"""Direct SM100 SiTU and MXFP8 launch for decode."""

import os

import torch

from aic.core.implementations import implementations
from aic.targets.nvgpu.linalg import read_linalg
from aic.importer.mlp.situ_quant import import_situ
from aic.problems.mlp.situ_quant import SituQuantProblem
from aic.sched.nvgpu.sm100.mlp.situ_quant import validate_situ
from aic.core.errors import PolyUnsupported


class SituQuant:
    def __init__(self, rows, return_activation=False, *, fast_activation=False):
        from aic.targets.nvgpu.sm100 import situ_quant  # noqa: F401

        problem = SituQuantProblem(rows, return_activation=return_activation, fast_activation=fast_activation)
        validate_situ(problem)
        source = import_situ(problem, regions=os.getenv("AIC_COMPUTE_REGIONS") == "1")
        self.device = torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.get_device_capability(self.device) != (10, 0):
            raise ValueError("SiTU MXFP8 requires SM100")
        bound = implementations.bind(
            "situ_quant", backend="nvgpu", route="kernel", exact=True,
            program=read_linalg(source), problem=problem,
        )
        if bound is None:
            raise PolyUnsupported("unsupported SiTU quantization")
        self.plan, self.module, self.launch = bound

    def __call__(self, x):
        p = self.plan.problem
        if (not isinstance(x, torch.Tensor) or x.device != self.device or torch.cuda.current_device() != self.device.index
                or x.dtype != torch.bfloat16 or x.shape != (p.rows, p.hidden * 2) or x.layout != torch.strided
                or not x.is_contiguous() or x.is_neg() or not x.data_ptr()):
            raise ValueError("expected contiguous BF16 Gate/Up output on the plan device")
        codes = x.new_empty((p.rows, p.hidden), dtype=torch.float8_e4m3fn)
        scales = x.new_empty((p.rows, p.hidden // 32), dtype=torch.uint8)
        outputs = (codes, scales)
        if p.return_activation:
            outputs += (x.new_empty(codes.shape),)
        self.launch([x, *outputs])
        return outputs
