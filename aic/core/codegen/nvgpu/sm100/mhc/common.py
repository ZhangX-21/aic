"""Aligned loads used by the four-stream mHC Pre and Head kernels."""
from aic.core.codegen.dtypes import bfloat16, float32, int32, int32x4, vector as vector_type
from aic.core.codegen.packing import words
from aic.core.dialects import arith, vector


def load_bf16_words(b, source, indices):
    """Load eight aligned BF16 lanes, retaining four registers until the point of use."""
    ty = vector_type(8, bfloat16)
    value = vector.load(b, source, indices, ty, alignment=16)
    return words(b, vector.bitcast(b, value, ty, int32x4))


def widen(b, wd, half):
    """element `half` of a packed bf16 pair as f32 (a bf16 is the high half of its float32)"""
    bits = arith.shli(b, wd, 16, int32) if half == 0 else arith.andi(b, wd, -65536, int32)
    return arith.bitcast(b, bits, int32, float32)
