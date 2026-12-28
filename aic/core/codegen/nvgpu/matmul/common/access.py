"""GEMM operand binding and guarded scalar accesses."""

from math import prod

from aic.core.codegen.dtypes import float32
from aic.core.codegen.layout import canonical_strides, strides
from aic.core.dialects import arith, memref
from aic.core.linalg import Array
from aic.core.errors import PolyUnsupported


def _validate_layout(view):
    if (not isinstance(view, Array) or view.dtype != float32
            or type(view.align) is not int or view.align < 4 or view.align & (view.align - 1)
            or any(type(d) is not int or d <= 0 for d in view.shape)
            or (view.strides is not None and (len(view.strides) != len(view.shape)
                or any(type(s) is not int or s < 0 for s in view.strides)))):
        raise PolyUnsupported("invalid GEMM operand layout or element type")


def _root(view):
    """Array.alias_of is a zero-offset reshape of dense storage, not a new allocation."""
    _validate_layout(view)
    seen = set()
    while view.alias_of is not None:
        if id(view) in seen:
            raise PolyUnsupported("cyclic GEMM alias chain")
        seen.add(id(view))
        parent = view.alias_of
        _validate_layout(parent)
        if parent.strides is not None and canonical_strides(parent.shape, parent.strides) is not None:
            raise PolyUnsupported("GEMM reshape requires dense backing storage")
        capacity = prod(parent.shape)
        span = 1 + sum((n - 1) * step for n, step in zip(view.shape, strides(view), strict=True))
        if prod(view.shape) != capacity or span > capacity or view.align > parent.align:
            raise PolyUnsupported("GEMM alias violates storage extent or alignment")
        view = parent
    return view


def validate_writeback(output, inputs):
    root = _root(output)
    if any(root is _root(x) for x in inputs):
        raise PolyUnsupported("GEMM cannot overwrite an input")


def validate_product_views(problem, arrays, epilogue, *, batch=None, parts=1, dense=False, vector_inputs=False):
    """Validate the caller's original argument order, before transpose or layout transforms."""
    extras = epilogue.extras if epilogue else ()
    if len(arrays) != 3 + len(extras) or not all(isinstance(a, Array) for a in arrays):
        raise PolyUnsupported("incorrect GEMM operand count or kind")
    if epilogue and any(x is not y for x, y in zip(arrays[2:], (epilogue.output, *extras), strict=True)):
        raise PolyUnsupported("GEMM writeback operands disagree with the epilogue")
    prefix = () if batch is None else (batch,)
    a, b, _ = problem.buffer_shapes
    shapes = (a, b, (parts * problem.m, problem.n))
    types = (problem.dtype_a, problem.dtype_b, problem.dtype_out)
    for view, shape, dtype in zip(arrays[:3], shapes, types, strict=True):
        if tuple(view.shape) != prefix + shape or view.dtype != dtype:
            raise PolyUnsupported("GEMM operand shape or type disagrees with the plan")
    output = arrays[2]
    validate_writeback(output, (*arrays[:2], *extras))
    if epilogue is not None:
        epilogue.validate_binding(shapes[2])
    for view in arrays[:3]:
        if dense and view.strides is not None and canonical_strides(view.shape, view.strides) is not None:
            raise PolyUnsupported("GEMM linear addressing requires dense matrices")
    if vector_inputs:
        for view in arrays[:2]:
            steps = strides(view)
            if steps[-1] != 1 or any(step % 4 for step in steps[:-1]):
                raise PolyUnsupported("GEMM vector loads require aligned contiguous rows")
    # Each non-singleton dimension must advance past the span of smaller strides.
    span = 1
    for step, size in sorted(zip(strides(output), output.shape, strict=True)):
        if size > 1 and step < span:
            raise PolyUnsupported("overlapping GEMM output strides")
        span += (size - 1) * step


def guarded_load(b, mem, indices, guards, zero):
    """Zero-fill out-of-bounds FP32 elements without issuing the invalid load."""
    condition = arith.all_of(b, guards)
    if condition is None:
        return memref.load(b, mem, indices)
    return b.if_(condition, lambda: memref.load(b, mem, indices), lambda: zero, [float32])


def guarded_store(b, value, mem, indices, guards):
    condition = arith.all_of(b, guards)
    if condition is None:
        memref.store(b, value, mem, indices)
    else:
        b.if_(condition, lambda: memref.store(b, value, mem, indices))
