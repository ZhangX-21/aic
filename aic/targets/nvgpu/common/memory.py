"""Alignment and overlap of external CUDA buffers."""


def _byte_range(t):
    # data_ptr already includes the storage offset. Strided views may have holes.
    start = t.data_ptr()
    count = t.numel()
    if count and not t.is_contiguous():
        count = 1 + sum((size - 1) * step for size, step in zip(t.shape, t.stride(), strict=True))
    return start, start + count * t.element_size()


def overlaps_any(output, tensors):
    """Conservative byte spans for strided tensors validated on the same device."""
    lo, hi = _byte_range(output)
    if lo == hi:
        return False
    for t in tensors:
        start, end = _byte_range(t)
        if start < end and lo < end and start < hi:
            return True
    return False


def dense_input(t):
    """The raw-pointer templates need dense, 16-byte aligned inputs."""
    t = t.resolve_neg().contiguous()
    return t.clone() if t.data_ptr() % 16 else t
