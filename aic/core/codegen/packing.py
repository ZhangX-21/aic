"""Backend-independent extraction and bitcasts for packed values."""

from aic.core.codegen.dtypes import bfloat16, bfloat16x2, float32, int32, pair_storage_type, vector as vector_type
from aic.core.dialects import arith, llvm, vector


def pack_pair(b, values, pair_type):
    """Keep the two lanes in order and bitcast the pair to a single integer."""
    word_type = pair_storage_type(pair_type)
    lo, hi = values
    pair = vector.from_elements(b, [lo, hi], pair_type)
    return llvm.bitcast(b, pair, pair_type, word_type)


def words(b, vec, n=4):
    """the n i32 elements of a vector<n x i32>"""
    ty = vector_type(n, int32)
    return [vector.extract(b, vec, [k], ty, int32) for k in range(n)]


def as_float(b, word):
    return arith.bitcast(b, word, int32, float32)


def bf16_halves(b, word):
    """Unpack the low and high bf16 halves of a word into two f32 values."""
    lo = as_float(b, arith.shli(b, word, 16, int32))
    hi = as_float(b, arith.andi(b, word, -65536, int32))
    return lo, hi


def packed_bf16(b, op, lhs, rhs):
    """Apply a binary operation to both bf16 lanes of two i32 words."""
    x = llvm.bitcast(b, lhs, int32, bfloat16x2)
    y = llvm.bitcast(b, rhs, int32, bfloat16x2)
    return llvm.bitcast(b, op(b, x, y, bfloat16x2), bfloat16x2, int32)


def round_bf16(b, value):
    """Reproduce the BF16 store and F32 reload at a fused kernel boundary."""
    rounded = arith.truncf(b, value, float32, bfloat16)
    return arith.extf(b, rounded, bfloat16, float32)
