"""Map logical statement coordinates to scalar, broadcast and vector accesses."""

import math

from aic.core.codegen.dtypes import GENERIC_PTR, float32, index, int64, vector as vector_type
from aic.core.dialects import arith, llvm, memref, vector


def coordinates(b, bounds, flat):
    result = []
    for axis, size in enumerate(bounds):
        stride = math.prod(bounds[axis + 1:])
        q = flat if stride == 1 else arith.divui(b, flat, stride, index)
        result.append(q if axis == 0 else arith.remui(b, q, size, index))
    return result


def indices(b, operand, point):
    result = []
    for pos, dim in enumerate(operand.dims):
        if isinstance(dim, int):
            value = point[dim]
            offset = operand.offset(pos)
            if offset:
                value = arith.addi(b, value, offset, index)
        else:
            value = b.index(dim[1])
        result.append(value)
    return result


def load_lanes(b, mem, operand, point, width):
    array = operand.array
    if array is None:
        return [operand.scalar_ssa] * width
    ix = indices(b, operand, point)
    if width == 1 or len(point) - 1 not in operand.dims:
        return [memref.load(b, mem[array.name], ix)] * width
    ty = vector_type(width, array.dtype)
    v = vector.load(b, mem[array.name], ix, ty, alignment=min(16, width * array.elem_bytes()))
    return [vector.extract(b, v, [i], ty, array.dtype) for i in range(width)]


def store_lanes(b, mem, ix, values, dtype, elem_bytes):
    if len(values) == 1:
        memref.store(b, values[0], mem, ix)
    else:
        ty = vector_type(len(values), dtype)
        vector.store(b, vector.from_elements(b, values, ty), mem, ix, ty,
                     alignment=min(16, len(values) * elem_bytes))


def address(b, mem, out, oix):
    """the global address (i64) of out[oix] (a dense row-major array of f32)"""
    flat = None if oix else b.index(0)
    stride = 1
    for ixv, bnd in zip(reversed(oix), reversed(out.shape)):
        term = ixv if stride == 1 else arith.muli(b, ixv, stride, index)
        flat = term if flat is None else arith.addi(b, flat, term, index)
        stride *= bnd
    mem_extract_aligned_pointer_as_index = memref.extract_aligned_pointer_as_index(b, mem[out.name])
    flat_offset = arith.muli(b, flat, 4, index)
    pa = arith.addi(b, mem_extract_aligned_pointer_as_index, flat_offset, index)
    return arith.cast(b, pa, int64)


def atomic_sum(b, mem, array, ix, value, *, flush=False):
    # The existing column path opts into FTZ. Preserve subnormals on split rows.
    array_ptr = llvm.inttoptr(b, address(b, mem, array, ix), int64, GENERIC_PTR)
    llvm.atomicrmw(b, llvm.AtomicBinOp.FADD, array_ptr, value, llvm.AtomicOrdering.MONOTONIC, float32,
                   syncscope=llvm.SyncScope.DEVICE, ignore_denormal_mode=flush)
