from aic.core.codegen.dtypes import GLOBAL_PTR, float32, int16x4, int32, int32x4, int64, int8
from aic.core.codegen.nvgpu.common.intrinsics import bf16x2, ceil_ftz, ftz_min, ftz_max, sigmoid_rn
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.packing import bf16_halves, words
from aic.core.dialects import arith, math, nvvm, vector
from aic.core.dialects.arith import ICmp


def rounded_pair(b, hi, lo):
    """bf16(hi), bf16(lo) packed (cvt.rn.bf16x2.f32) and widened back: (lo, hi) as f32"""
    return bf16_halves(b, bf16x2(b, hi, lo))


def lane_peak(b, values):
    magnitudes = [math.absf(b, z, float32) for z in values]
    while len(magnitudes) > 1:
        magnitudes = [ftz_max(b, a, c) for a, c in zip(magnitudes[::2], magnitudes[1::2])]
    return ftz_max(b, magnitudes[0], b.f32("1.0e-10"))


def e4m3_scale(b, amax, *, divide=False):
    """Preserve the Q division and the gate rounded reciprocal multiply."""
    if divide:
        ratio = nvvm.divf(b, amax, b.f32(448.), float32, approx=True, ftz=True)
    else:
        ratio = nvvm.mulf(b, amax, b.f32("0x3B124925"), float32, rnd=nvvm.FPRoundingMode.RN, ftz=True)
    exponent = ceil_ftz(b, nvvm.log2(b, ratio, float32, ftz=True))
    biased = nvvm.addf(b, exponent, b.f32(127.0), float32, ftz=True)
    bounded = ftz_min(b, ftz_max(b, biased, b.f32(0.0)), b.f32(254.0))
    power = nvvm.subf(b, b.f32(127.0), bounded, float32, ftz=True)
    return bounded, nvvm.ex2(b, power, float32, ftz=True)


def scaled_e4m3(b, value, inverse):
    scaled = nvvm.mulf(b, value, inverse, float32, rnd=nvvm.FPRoundingMode.RN, ftz=True)
    return ftz_min(b, ftz_max(b, scaled, b.f32(-448.0)), b.f32(448.0))


def pack_e4m3_pairs(b, values, inverse):
    """Convert high then low, with the even lane in the low byte."""
    codes = []
    for i in range(0, len(values), 2):
        hi = scaled_e4m3(b, values[i + 1], inverse)
        lo = scaled_e4m3(b, values[i], inverse)
        codes.append(nvvm.convert_f32x2_to_f8x2(b, hi, lo, rnd=nvvm.FPRoundingMode.RN, sat=nvvm.SaturationMode.SATFINITE))
    return codes


def emit_gate_quant(plan):
    p = plan.problem
    H, OLD, GLD = p.width, p.xs, p.gs
    threads = plan.block[0]
    b = KernelBuilder([GLOBAL_PTR] * 4)                                           # O, GATE, Q, SF
    O, GATE, Q, SF = b.args
    i32 = b.i32
    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)
    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)
    thread_x = b.read_thread_x()
    block_x = b.read_block_x()
    block_x_offset = arith.muli(b, block_x, threads, int32)
    v = arith.addi(b, block_x_offset, thread_x, int32)

    v_high = arith.shrui(b, v, i32((H // 8).bit_length() - 1), int32)
    row = arith.cast(b, v_high, int64)
    v_masked = arith.andi(b, v, H // 8 - 1, int32)
    v_i64 = arith.cast(b, v_masked, int64)
    col2 = arith.muli(b, v_i64, 16, int64)
    row_offset = arith.muli(b, row, OLD * 2, int64)
    ow_base = arith.addi(b, row_offset, col2, int64)
    o_ptr = b.gep(O, ow_base)
    o_value = b.ld(o_ptr, int32x4, alignment=16, invariant=True)
    ow = words(b, o_value)
    row_offset = arith.muli(b, row, GLD * 2, int64)
    gw_base = arith.addi(b, row_offset, col2, int64)
    gate_ptr = b.gep(GATE, gw_base)
    gate_value = b.ld(gate_ptr, int32x4, alignment=16, invariant=True)
    gw = words(b, gate_value)
    gate_quant_vector(b, ow, gw, v, Q, SF)
    return b.func("mla_sigmoid_gate_quant", max_threads=threads)


def gate_quant_vector(b, ow, gw, v, Q, SF):
    """Quantize eight BF16 products per lane, with four adjacent lanes per scale."""
    i32 = b.i32
    y = []
    for o_, g_ in zip(ow, gw):                                              # y = bf16(o * bf16(sigmoid(gate))) per pair
        slo, shi = rounded_pair(b, *[sigmoid_rn(b, g) for g in reversed(bf16_halves(b, g_))])
        olo, ohi = bf16_halves(b, o_)
        ohi_times_shi = nvvm.mulf(b, ohi, shi, float32, rnd=nvvm.FPRoundingMode.RN, ftz=True)
        olo_times_slo = nvvm.mulf(b, olo, slo, float32, rnd=nvvm.FPRoundingMode.RN, ftz=True)
        y += rounded_pair(b, ohi_times_shi, olo_times_slo)
    am = lane_peak(b, y)
    # Every warp is full. XOR by 2 and 1 stays inside the four-lane group.
    msk = i32(-1)
    for sh in (2, 1):
        msk_peer = nvvm.shfl_sync(b, nvvm.ShflKind.BFLY, msk, am, i32(sh), i32(31), float32)
        am = ftz_max(b, am, msk_peer)
    be, inv = e4m3_scale(b, am)
    codes = pack_e4m3_pairs(b, y, inv)
    codes_vec = vector.from_elements(b, codes, int16x4)
    v_i64 = arith.cast(b, v, int64)
    v_offset = arith.muli(b, v_i64, 8, int64)
    q_ptr = b.gep(Q, v_offset)
    b.st(codes_vec, q_ptr, int16x4, alignment=8)

    def scale():
        v_high = arith.shrui(b, v, 2, int32)
        v_i64 = arith.cast(b, v_high, int64)
        sa = b.gep(SF, v_i64)
        be_fptoui = arith.fptoui(b, be, float32, int32)
        be_i8 = arith.trunci(b, be_fptoui, int32, int8)
        b.st(be_i8, sa, int8)
    v_masked = arith.andi(b, v, 3, int32)
    b.if_(arith.cmpi(b, ICmp.EQ, v_masked, 0, int32), scale)
