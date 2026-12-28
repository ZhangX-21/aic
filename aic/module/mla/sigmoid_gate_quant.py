"""Standalone MLA gate multiplication and MXFP8 quantization."""
import torch

from .mla_decode import bind


class SigmoidGateQuant:
    def __init__(self, width=4096, threads=128):
        self.width = width
        self.threads = threads
        self.cache = {}

    def bind(self, x, gate):
        device = torch.device("cuda", torch.cuda.current_device())
        for t in (x, gate):
            if (not isinstance(t, torch.Tensor) or t.device != device or t.layout != torch.strided
                    or t.dtype != torch.bfloat16 or t.ndim != 2 or t.size(1) != self.width
                    or t.stride(1) != 1 or t.is_neg() or not t.data_ptr() or t.data_ptr() % 16):
                raise ValueError("expected aligned BF16 rows on the current CUDA device")
        if x.shape != gate.shape:
            raise ValueError("gate and activation shapes must match")
        return bind(self.cache, "mla_gatequant", (x, gate), self.threads)

    def __call__(self, x, gate):
        launch = self.bind(x, gate)
        return self.run(launch, x, gate)

    @staticmethod
    def run(launch, x, gate):
        codes = torch.empty(x.shape, device=x.device, dtype=torch.float8_e4m3fn)
        scales = torch.empty((x.size(0), x.size(1) // 32), device=x.device, dtype=torch.uint8)
        launch([x, gate, codes, scales])
        return codes, scales
