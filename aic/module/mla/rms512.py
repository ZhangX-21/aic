"""Standalone BF16 RMSNorm for MLA decode."""
import torch

from .mla_decode import bind


class Rmsnorm512:
    """Prewarm each layout before capture. The weight must be ready before launch."""

    def __init__(self, eps, *, warps=1):
        self.eps = eps
        self.warps = warps
        self.cache = {}

    def bind(self, x, weight):
        device = torch.device("cuda", torch.cuda.current_device())
        for t in (x, weight):
            if (not isinstance(t, torch.Tensor) or t.device != device or t.layout != torch.strided
                    or t.dtype != torch.bfloat16 or t.is_neg() or not t.data_ptr() or t.data_ptr() % 32):
                raise ValueError("expected 32-byte aligned BF16 tensors on the current GPU")
        if (x.ndim != 2 or x.size(1) != 512 or x.stride(1) != 1
                or weight.shape != (512,) or not weight.is_contiguous()):
            raise ValueError("expected 512 columns and a contiguous weight vector")
        return bind(self.cache, "mla_knorm", (x, weight), self.warps, self.eps)

    def __call__(self, x, weight):
        launch = self.bind(x, weight)
        return self.run(launch, x, weight)

    @staticmethod
    def run(launch, x, weight):
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        launch([x, weight, out])
        return out
