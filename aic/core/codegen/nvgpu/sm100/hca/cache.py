"""Shared SM100 HCA cache encoding for uncompressed and C128 keys."""
from aic.core.codegen.dtypes import float32, int32
from aic.core.dialects import arith, math, nvvm


def rotary_pair(b, x, y, c, s, *, contract_real):
    # C128 rounds both products before subtraction. SWA contracts the first.
    ys = arith.mulf(b, y, s, float32)
    rn = nvvm.FPRoundingMode.RN
    if contract_real:
        re = nvvm.fma(b, c, x, arith.negf(b, ys, float32), rn, float32)
    else:
        re = arith.subf(b, arith.mulf(b, c, x, float32), ys, float32)
    im = nvvm.fma(b, s, x, arith.mulf(b, c, y, float32), rn, float32)
    return nvvm.convert_f32x2_to_bf16x2(b, im, re, rnd=rn)


def quant_pair(b, x, y):
    """One warp owns a 64-value group. Return packed E4M3 and exponent bits."""
    f = b.f32
    peak = arith.maxnumf(b, math.absf(b, x, float32), math.absf(b, y, float32), float32)
    peak = nvvm.redux_sync(b, nvvm.ReductionKind.FMAX, peak, b.i32(-1), float32)
    floor = arith.maxnumf(b, peak, f("0x38D1B717"), float32)
    ratio = nvvm.divf(b, floor, f(448.0), float32, rnd=nvvm.FPRoundingMode.RN)
    biased = arith.addi(b, arith.bitcast(b, ratio, float32, int32), 0x7FFFFF, int32)
    exponent = arith.andi(b, biased, -0x800000, int32)
    inv = arith.bitcast(b, arith.subi(b, b.i32(0x7F000000), exponent, int32), int32, float32)

    def clamp(v):
        scaled = arith.mulf(b, v, inv, float32)
        return arith.maxnumf(b, arith.minnumf(b, scaled, f(448.0), float32), f(-448.0), float32)

    pair = nvvm.convert_f32x2_to_f8x2(b, clamp(y), clamp(x), rnd=nvvm.FPRoundingMode.RN,
                                       sat=nvvm.SaturationMode.SATFINITE)
    return pair, biased
