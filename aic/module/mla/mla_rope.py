"""Standalone MLA rotary embedding for decode."""
import torch

from .mla_decode import bind


def _span(t):
    last = sum((size - 1) * stride for size, stride in zip(t.shape, t.stride()))
    return t.data_ptr(), t.data_ptr() + (last + 1) * t.element_size()


class Rope64:
    """Rotate Q and K in place. Positions must index valid rows of the supplied table."""

    def __init__(self, threads=128):
        self.threads = threads
        self.cache = {}

    def bind(self, q, k, cos_sin_cache, positions):
        device = torch.device("cuda", torch.cuda.current_device())
        table = cos_sin_cache
        for t, dtype, alignment in ((q, torch.bfloat16, 16), (k, torch.bfloat16, 16),
                                    (table, torch.float32, 16), (positions, torch.int64, 8)):
            if (not isinstance(t, torch.Tensor) or t.device != device or t.layout != torch.strided
                    or t.dtype != dtype or t.is_neg() or not t.data_ptr() or t.data_ptr() % alignment):
                raise ValueError("expected aligned RoPE inputs on the current device")
        if (any(t.ndim != 3 or t.size(2) != 64 or t.stride(2) != 1 or t.requires_grad for t in (q, k))
                or q.size(0) != k.size(0)):
            raise ValueError("expected matching writable BF16 head views")
        if (table.ndim != 2 or table.size(1) != 64 or not table.size(0) or not table.is_contiguous()
                or positions.shape != (q.size(0),) or not positions.is_contiguous()):
            raise ValueError("expected dense FP32 table and one int64 position per token")
        spans = [_span(t) for t in (q, k, table, positions)]
        for i, (start, end) in enumerate(spans[:2]):
            if any(start < right and left < end for left, right in spans[i + 1:]):
                raise ValueError("writable rotary spans must be disjoint from other inputs")
        return bind(self.cache, "mla_rope", (q, k, table, positions), self.threads)

    def __call__(self, q, k, cos_sin_cache, positions):
        launch = self.bind(q, k, cos_sin_cache, positions)
        return self.run(launch, q, k, cos_sin_cache, positions)

    @staticmethod
    def run(launch, q, k, table, positions):
        launch([q, k, table, positions])
