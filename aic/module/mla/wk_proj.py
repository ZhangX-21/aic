"""BF16 MLA indexer projection with an explicit two-token library path."""
import torch
from torch.nn import functional as F

from aic.core.implementations import implementations
from aic.targets.nvgpu.sm100.wk_proj import bind_wk_proj  # noqa: F401
from aic.targets.nvgpu.common.contracts import projection_problem
from aic.core.errors import PolyUnsupported
from .mla_decode import ColdCapture


class WkProj:
    """Single-stream operator. Warm up each native shape and stride before graph capture."""

    def __init__(self, stages=16):
        self.stages = stages
        self.cache = {}

    def bind(self, x, weight):
        if (x.ndim != 2 or x.size(1) != 4096 or weight.shape != (192, 4096)
                or x.layout != torch.strided or weight.layout != torch.strided
                or not weight.is_contiguous() or x.stride(1) != 1
                or x.stride(0) < 4096 or x.stride(0) % 8
                or type(self.stages) is not int or self.stages not in (8, 16)):
            raise ValueError("invalid WK geometry")
        for tensor in (x, weight):
            if (not tensor.is_cuda or tensor.device.index != torch.cuda.current_device()
                    or tensor.dtype != torch.bfloat16 or tensor.is_neg()
                    or not tensor.data_ptr() or tensor.data_ptr() % 16):
                raise ValueError("expected aligned BF16 inputs on current CUDA device")
        if x.size(0) == 2:
            # Keep the BF16 range even under an outer FP16 autocast context.
            return None
        if torch.cuda.get_device_capability() != (10, 0):
            raise ValueError("WK requires SM100")
        key = (x.device, x.size(0), x.stride(0), self.stages)
        if key not in self.cache:
            if torch.cuda.is_current_stream_capturing():
                raise ColdCapture("warm up WK before capture")
            problem = projection_problem("wk", x.size(0), 192, 4096, stride=x.stride(0))
            launch = implementations.bind("wk_proj", backend="nvgpu", route="kernel", exact=True,
                                          problem=problem, stages=self.stages)
            if launch is None:
                raise PolyUnsupported("no WK projection implementation")
            self.cache[key] = launch
        return self.cache[key]

    def __call__(self, x, weight):
        launch = self.bind(x, weight)
        if launch is None:
            with torch.autocast("cuda", enabled=False):
                return F.linear(x, weight)
        return self.run(launch, x, weight)

    @staticmethod
    def run(launch, x, weight):
        out = x.new_empty((x.size(0), 192))
        launch([x, weight, out])
        return out
