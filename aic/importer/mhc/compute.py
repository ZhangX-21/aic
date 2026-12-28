"""Shared scalar arithmetic for mHC import and kernel emission."""

from aic.core.dialects import arith, math
from aic.core.dtypes import bfloat16, float32, int32


def mix_streams(builder, layer, scale, rows, weights):
    """Round the first product before accumulating in FP32, then narrow once."""
    first = arith.mulf(builder, weights[0], rows[0], float32)
    acc = math.fma(builder, scale, layer, first, float32)
    for weight, row in zip(weights[1:], rows[1:], strict=True):
        acc = math.fma(builder, weight, row, acc, float32)
    return arith.truncf(builder, acc, float32, bfloat16)


def sigmoid(b, z, one):
    return arith.divf(b, one, arith.addf(b, one, math.exp(b, arith.negf(b, z))))


def head_gate(b, dot, square_sum, scale, bias, count, norm_eps, hc_eps, one):
    mean = arith.divf(b, square_sum, count)
    inv = math.rsqrt(b, arith.addf(b, mean, norm_eps))
    z = arith.addf(b, arith.mulf(b, arith.mulf(b, dot, inv), scale), bias)
    return arith.addf(b, sigmoid(b, z, one), hc_eps)


def weighted_sum(b, gates, values, *, initial=None):
    acc = (arith.mulf(b, gates[0], values[0]) if initial is None
           else math.fma(b, gates[0], values[0], initial))
    for gate, value in zip(gates[1:], values[1:], strict=True):
        acc = math.fma(b, gate, value, acc)
    return arith.truncf(b, acc, float32, bfloat16)


def scale_exponent(b, magnitude_bits):
    """UE8M0 exponent from the low 16 bits of a BF16 magnitude."""
    rounded = arith.addi(b, magnitude_bits, 31, int32)
    exponent = arith.andi(b, arith.shrui(b, rounded, 7, int32), 255, int32)
    return arith.addi(b, arith.maxui(b, exponent, 93, int32), -8, int32)


def mx_exponent(b, peak):
    """Apply the mHC BF16 rounding rule to a group maximum widened to FP32."""
    bits = arith.shrui(b, arith.bitcast(b, peak, float32, int32), 16)
    return arith.uitofp(b, scale_exponent(b, bits), int32, float32)
