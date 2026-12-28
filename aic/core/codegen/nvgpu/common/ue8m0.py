"""Shared per-128 scaling and packed BF16 to E4M3 conversion."""

from aic.core.codegen.dtypes import bfloat16x2, float32, int32
from aic.core.codegen.nvgpu.common.intrinsics import bf16x2_max_abs
from aic.core.codegen.packing import bf16_halves
from aic.core.dialects import arith, gpu, llvm, nvvm


def group_max(b, vals, offsets, *, packed_abs):
    """Reduce 128 values across the lanes that own one quantization group."""
    magnitudes = vals if packed_abs else [arith.andi(b, wd, 0x7FFF7FFF) for wd in vals]
    maxima = [llvm.bitcast(b, wd, int32, bfloat16x2) for wd in magnitudes]
    while len(maxima) > 1:
        pairs = zip(maxima[::2], maxima[1::2], strict=True)
        if packed_abs:
            maxima = [bf16x2_max_abs(b, x, y) for x, y in pairs]
        else:
            maxima = [arith.maxnumf(b, x, y, bfloat16x2) for x, y in pairs]
    bits = llvm.bitcast(b, maxima[0], bfloat16x2, int32)
    mx = arith.maxnumf(b, *bf16_halves(b, arith.andi(b, bits, 0x7FFF7FFF)), float32)
    for off in offsets:
        other, _ = gpu.shuffle(b, gpu.ShuffleMode.XOR, mx, b.i32(off), b.i32(32), float32)
        mx = arith.maxnumf(b, mx, other)
    return mx


def exponent(b, mx):
    mx_max = arith.maxnumf(b, mx, b.f32(1e-10), float32)
    raw = arith.mulf(b, mx_max, b.f32(1.0 / 448.0), float32)
    u = arith.bitcast(b, raw, float32, int32)
    # Positive, floored magnitude: carry any nonzero mantissa into the exponent.
    return arith.shrui(b, arith.addi(b, u, 0x7FFFFF, int32), 23, int32)


def encode_pairs(b, vals, exp):
    exp_delta = arith.subi(b, 254, exp, int32)
    ib = arith.shli(b, exp_delta, 23, int32)
    # The multiplier and the clamp are applied to the packed pairs, as the library does (__hmul2, __hmin2): 2^k and 448 are exact in bf16,
    # the product is rounded to bf16, min.bf16x2 returns the non-NaN operand. Widen for conversion since SM100 lacks direct BF16x2 to E4M3x2.
    ib_high = arith.shrui(b, ib, 16, int32)
    ib_masked = arith.andi(b, ib, -65536, int32)
    qpair = arith.ori(b, ib_high, ib_masked, int32)
    multiplier = llvm.bitcast(b, qpair, int32, bfloat16x2)
    limit = llvm.bitcast(b, b.i32(0x43E043E0), int32, bfloat16x2)
    codes = []
    for wd in vals:
        pair = llvm.bitcast(b, wd, int32, bfloat16x2)
        scaled = arith.mulf(b, pair, multiplier, bfloat16x2)
        clipped = arith.minnumf(b, scaled, limit, bfloat16x2)
        lo, hi = bf16_halves(b, llvm.bitcast(b, clipped, bfloat16x2, int32))
        codes.append(nvvm.convert_f32x2_to_f8x2(
            b, hi, lo, rnd=nvvm.FPRoundingMode.RN, sat=nvvm.SaturationMode.SATFINITE
        ))
    return codes
