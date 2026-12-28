"""Compile-time vector access selection for dense, sliced and broadcast operands."""

from aic.core.codegen.layout import strides
from aic.sched.strategy import vectorization_enabled


def max_contiguous_width(accesses, extent, *, contiguous=None):
    """Select a common lane count for (array, element offset) pairs, with scalar access as the final fallback."""
    if extent <= 1 or not accesses:
        return 1
    width = 16 // min(array.elem_bytes() for array, _ in accesses)
    if contiguous is None:
        contiguous = extent
    if contiguous <= 1:
        return 1
    for array, offset in accesses:
        steps = strides(array)
        if not steps or steps[-1] != 1:
            return 1
        # Narrowing preserves every earlier operand's power-of-two divisibility guarantees.
        while width > 1:
            alignment = min(16, width * array.elem_bytes())
            if (extent % width == 0 and contiguous % width == 0 and offset % width == 0
                    and array.align % alignment == 0 and array.align >= alignment
                    and all(size <= 1 or step % width == 0 for size, step in zip(array.shape[:-1], steps[:-1]))):
                break
            width //= 2
        if width == 1:
            return 1
    return width


def max_vector_width(operands, axis, extent, *, contiguous=None):
    """Broadcast operands are shared across lanes and impose no vector alignment requirements."""
    accesses = []
    for operand in operands:
        array = operand.array
        if array is None or axis not in operand.dims:
            continue
        if operand.dims[-1] != axis or operand.dims.count(axis) != 1:
            return 1
        offset = sum(operand.offset(i) * step for i, step in enumerate(strides(array)))
        accesses.append((array, offset))
    return max_contiguous_width(accesses, extent, contiguous=contiguous)


def contiguous_width(accesses, extent, *, contiguous=None):
    return max_contiguous_width(accesses, extent, contiguous=contiguous) if vectorization_enabled() else 1


def vector_width(operands, axis, extent, *, contiguous=None):
    return max_vector_width(operands, axis, extent, contiguous=contiguous) if vectorization_enabled() else 1
