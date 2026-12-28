"""Shared launch contract for SM100 FP8 products."""

import torch

from ..common.memory import overlaps_any


def fp8_operands(kernel, a, b, sa, sb, out, *, alignment=16, repair=False):
    m, n, k = kernel.shape
    mode, device = kernel.scaled, kernel.module.device

    def check(t, shape, types):
        if (not isinstance(t, torch.Tensor) or t.device != device or t.layout != torch.strided
                or t.shape != shape or t.dtype not in types or t.is_neg() or not t.is_contiguous()):
            raise ValueError("invalid FP8 tensor shape, device, type or layout")

    for x, rows in ((a, m), (b, n)):
        check(x, (rows, k), (torch.float8_e4m3fn, torch.uint8))
    if mode == "block":
        check(sa, (m, k // 512), (torch.int32,))
        check(sb, (n // 128, k // 512), (torch.int32,))
    elif mode:
        for scale, shape in ((sa, (m, 1)), (sb, (1, n))):
            if not isinstance(scale, torch.Tensor):
                raise ValueError("missing FP8 scales")
            if mode == "tensor":
                if scale.numel() != 1:
                    raise ValueError("expected scalar FP8 scales")
                shape = scale.shape
            elif scale.ndim == 1:
                shape = (max(shape),)
            check(scale, shape, (torch.float32,))
    elif sa is not None or sb is not None:
        raise ValueError("unexpected FP8 scales")
    if out is not None:
        check(out, (m, n), (torch.bfloat16,))
        if out.data_ptr() % (4 if repair else 16) or overlaps_any(out, (a, b, sa, sb) if mode else (a, b)):
            raise ValueError("misaligned or aliased FP8 output")

    def aligned(x, size):
        if x.data_ptr() % size == 0:
            return x
        if repair:
            return x.clone()
        raise ValueError("misaligned FP8 operand")

    a, b = aligned(a, alignment), aligned(b, alignment)
    if mode == "row":
        sb = aligned(sb, 8 if repair else 16)
    if out is None:
        out = torch.empty(m, n, dtype=torch.bfloat16, device=device)
    return [a, b, out, sa, sb] if mode else [a, b, out]
