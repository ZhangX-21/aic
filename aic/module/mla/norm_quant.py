"""MLA Q latent normalization and unswizzled MXFP8 quantization."""
import torch

from .mla_decode import bind


def norm_layout(x, weight):
    if not torch.cuda.is_available():
        return False
    device = torch.device("cuda", torch.cuda.current_device())
    return (all(isinstance(t, torch.Tensor) and t.device == device and t.dtype == torch.bfloat16
                and t.layout == torch.strided and not t.is_neg() and t.data_ptr() and t.data_ptr() % 16 == 0
                for t in (x, weight)) and x.ndim == 2 and x.size(1) == 1024 and x.stride(1) == 1
            and 1 <= x.size(0) <= 8 and 1024 <= x.stride(0) < 2**31 and x.stride(0) % 8 == 0
            and weight.shape == (1024,) and weight.is_contiguous()
            and torch.cuda.get_device_capability(device) == (10, 0))


class RmsNormQuant:
    """Prewarm on each device and layout. Weight must be ready before PDL waits."""

    def __init__(self, width, eps, *, warps=None):
        self.width = width
        self.eps = eps
        self.warps = warps
        self.cache = {}

    def bind(self, x, weight):
        if not norm_layout(x, weight):
            raise ValueError("expected aligned SM100 BF16 latent rows and contiguous weight")
        if self.width != x.size(1):
            raise ValueError("width mismatch")
        return bind(self.cache, "mla_qnorm", (x, weight), self.warps, self.eps)

    def __call__(self, x, weight):
        launch = self.bind(x, weight)
        return self.run(launch, x, weight)

    @staticmethod
    def run(launch, x, weight):
        q = torch.empty(x.shape, device=x.device, dtype=torch.float8_e4m3fn)
        sf = torch.empty((x.size(0), 32), device=x.device, dtype=torch.uint8)
        launch([x, weight, q, sf])
        return q, sf
