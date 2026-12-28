"""Warp-wide NeoX, Hadamard and E4M3 components shared by both indexer kernels."""
from aic.core.codegen.dtypes import bfloat16, float32, int16x2, int32
from aic.core.dialects import arith, math, nvvm, vector
from aic.core.dialects.arith import ICmp

from .intrinsics import rcp_rn


def indexer_transform(b, lane, rope_lane, y, cs, sn, *, round_bf16):
    """Rotate, signal dependents and normalize the Hadamard result before FP8 encoding."""
    i32, f = b.i32, b.f32

    def bfly(v, d):
        return nvvm.shfl_sync(b, nvvm.ShflKind.BFLY, i32(-1), v, i32(d), i32(31), float32)

    # neox rope on lanes 0..15 (values 0..63): the first half takes -sin * other
    oth = [bfly(v, 8) for v in y]
    lane_masked = arith.andi(b, lane, 8, int32)
    first = arith.cmpi(b, ICmp.EQ, lane_masked, 0, int32)
    for i in range(4):
        t = arith.mulf(b, sn[i], oth[i], float32)
        t_neg = arith.negf(b, t, float32)
        first_selected = arith.select(b, first, t_neg, t, float32)
        y_acc = math.fma(b, y[i], cs[i], first_selected, float32)
        y[i] = arith.select(b, rope_lane, y_acc, y[i], float32)
    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)
    # Hadamard 128: two in-lane butterflies, then across lanes (lane & mask: other - x, else x + other)
    d0 = arith.addf(b, y[0], y[1], float32)
    d1 = arith.subf(b, y[0], y[1], float32)
    d2 = arith.addf(b, y[2], y[3], float32)
    d3 = arith.subf(b, y[2], y[3], float32)
    h = [arith.addf(b, d2, d0, float32), arith.addf(b, d1, d3, float32), arith.subf(b, d0, d2, float32), arith.subf(b, d1, d3, float32)]
    for mask in (1, 2, 4, 8, 16):
        lane_masked = arith.andi(b, lane, mask, int32)
        low = arith.cmpi(b, ICmp.EQ, lane_masked, 0, int32)

        def compute_h(x):
            x_neg = arith.negf(b, x, float32)
            low_selected = arith.select(b, low, x, x_neg, float32)
            x_bfly = bfly(x, mask)
            return arith.addf(b, low_selected, x_bfly, float32)

        h = [compute_h(x) for x in h]
    r128 = nvvm.rsqrt(b, f(128.0), float32)

    def compute_q(x):
        r128_times_x = arith.mulf(b, r128, x, float32)
        if not round_bf16:
            return r128_times_x
        r128_bf16 = arith.truncf(b, r128_times_x, float32, bfloat16)
        return arith.extf(b, r128_bf16, bfloat16, float32)

    q = [compute_q(x) for x in h]
    am = math.absf(b, q[0], float32)
    for x in q[1:]:
        x_abs = math.absf(b, x, float32)
        am = arith.maxnumf(b, am, x_abs, float32)
    am_redux_sync = nvvm.redux_sync(b, nvvm.ReductionKind.FMAX, am, i32(-1), float32)
    mx = arith.maxnumf(b, am_redux_sync, f("0x38D1B717"), float32)
    sc = nvvm.divf(b, mx, f(448.0), float32, rnd=nvvm.FPRoundingMode.RN)
    rc = rcp_rn(b, sc)
    return q, sc, rc


def pack_indexer_codes(b, q, rc):
    """Clamp four lanes and pack E4M3 pairs in memory order."""
    f = b.f32

    def quantize(x):
        rc_times_x = arith.mulf(b, rc, x, float32)
        rc_min = arith.minnumf(b, rc_times_x, f(448.0), float32)
        return arith.maxnumf(b, rc_min, f(-448.0), float32)

    q = [quantize(x) for x in q]
    codes = [nvvm.convert_f32x2_to_f8x2(b, q[2 * k + 1], q[2 * k],
                                        rnd=nvvm.FPRoundingMode.RN, sat=nvvm.SaturationMode.SATFINITE) for k in range(2)]
    return vector.from_elements(b, codes, int16x2)
