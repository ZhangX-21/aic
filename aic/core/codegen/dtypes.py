"""MLIR type spellings and helpers shared by code generation backends."""

import struct

# Keep scalar imports available to existing kernel builders.
from aic.core.dtypes import check_integer_type as check_integer_type
from aic.core.dtypes import bfloat16, float16, float32, index, int8, int16, int32, int64
from aic.core.dtypes import float8_e4m3fn as float8_e4m3fn
from aic.core.dtypes import int1 as int1

# GPU memref address spaces
WORKGROUP = "#gpu.address_space<workgroup>"
PRIVATE = "#gpu.address_space<private>"

# LLVM pointer types for global, shared and cluster memory.
GENERIC_PTR = "!llvm.ptr"
CLUSTER_PTR = "!llvm.ptr<7>"
GLOBAL_PTR = "!llvm.ptr<1>"
SHARED_PTR = "!llvm.ptr<3>"


def llvm_struct(*fields, count=None):
    """Build a literal LLVM struct with ordered fields or one type repeated count times."""
    if count is not None:
        if len(fields) != 1:
            raise TypeError("count requires exactly one field type")
        if type(count) is not int or count <= 0:
            raise ValueError("count must be a positive integer")
        fields *= count
    return f"!llvm.struct<({', '.join(fields)})>"


F32X4_STRUCT = llvm_struct(float32, count=4)
I32X4_STRUCT = llvm_struct(int32, count=4)


def vector(shape, element_type):
    """Build a fixed-size MLIR vector type, e.g. vector(4, int32) or vector((2, 4), float32)."""
    dims = (shape,) if isinstance(shape, int) else tuple(shape)
    if not dims or any(type(dim) is not int or dim <= 0 for dim in dims):
        raise ValueError(f"Expected positive integer vector dimensions, got {dims}")
    sizes = "x".join(map(str, dims))
    return f"vector<{sizes}x{element_type}>"


# Frequently used MLIR vectors. Other widths and multidimensional shapes use vector().
int8x2 = vector(2, int8)
int16x2 = vector(2, int16)
int32x2 = vector(2, int32)
int64x2 = vector(2, int64)
float16x2 = vector(2, float16)
bfloat16x2 = vector(2, bfloat16)
float32x2 = vector(2, float32)

int16x4 = vector(4, int16)
int32x4 = vector(4, int32)
bfloat16x4 = vector(4, bfloat16)
float32x4 = vector(4, float32)

_PAIR_STORAGE = {
    int8x2: int16,
    int16x2: int32,
    float16x2: int32,
    bfloat16x2: int32,
    int32x2: int64,
    float32x2: int64,
}


def pair_storage_type(pair_type):
    """Integer with the same bit width as a supported two-lane vector."""
    try:
        return _PAIR_STORAGE[pair_type]
    except KeyError:
        raise TypeError(f"Unsupported packed pair type: {pair_type}") from None


def f32_hex(value):
    """Return the IEEE 754 binary32 bits as an MLIR hexadecimal literal."""
    return "0x" + struct.pack(">f", value).hex().upper()


def memref_type(shape, element_type, space=None, *, strides=None, offset=None):
    """Build a ranked memref. An empty shape denotes a scalar and '?' a dynamic dimension."""
    dims = (shape,) if isinstance(shape, (int, str)) else tuple(shape)
    parts = ["x".join([*map(str, dims), element_type])]
    if strides is not None:
        if len(strides) != len(dims):
            raise ValueError("Expected one stride per dimension")
        suffix = "" if offset is None else f", offset: {offset}"
        parts.append(f"strided<[{', '.join(map(str, strides))}]{suffix}>")
    elif offset is not None:
        raise ValueError("An offset requires explicit strides")
    if space is not None:
        parts.append(space)
    return f"memref<{', '.join(parts)}>"


def smem_type(nbytes):
    """Type of a shared memory buffer of the given size in bytes."""
    return memref_type(nbytes, int8, WORKGROUP)
