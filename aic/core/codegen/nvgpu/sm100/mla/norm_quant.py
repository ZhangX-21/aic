"""HALOps unswizzled RMSNorm. One lane owns a contiguous group of 32."""
from aic.core.codegen.dtypes import (
    GLOBAL_PTR, f32_hex, float32, index, int8, int16, int32, int32x4, int64, vector as vector_type,
)
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.packing import bf16_halves, words
from .fusion import warp_row_sum
from .sigmoid_gate_quant import e4m3_scale, lane_peak, rounded_pair
from aic.core.dialects import arith, nvvm, vector


def emit_norm_quant(plan):
    b = KernelBuilder([GLOBAL_PTR] * 4)
    x, weight, codes, scales = b.args
    p = plan.problem
    thread = b.thread_x_index()
    row = b.block_x_index() if plan.grid[0] > 1 else arith.const(b, 0, index)
    if plan.block[0] > 32:
        base = arith.muli(b, row, plan.block[0] // 32, index)
        row = arith.addi(b, base, arith.divui(b, thread, 32, index), index)
    lane = arith.remui(b, thread, 32, index)

    def offset(ptr, i, stride):
        return b.gep(ptr, arith.muli(b, arith.cast(b, i, int64), stride, int64))

    def load(ptr):
        start = offset(ptr, lane, 64)
        packed = [b.ld(start, int32x4, i, alignment=16) for i in range(0, 64, 16)]
        return [v for vec in packed for w in words(b, vec) for v in bf16_halves(b, w)]

    gamma = load(weight)
    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)
    values = load(offset(x, row, p.stride * 2))
    if plan.trigger_after_load:
        nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)
    rn = nvvm.FPRoundingMode.RN
    total = b.f32(0.0)
    for v in values:
        total = nvvm.fma(b, v, v, total, rn, float32, ftz=True)
    total = warp_row_sum(b, total, ftz=True)
    if not plan.trigger_after_load:
        nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)
    mean = nvvm.divf(b, total, b.f32(1024.0), float32, approx=True, ftz=True)
    rms = nvvm.rsqrt(b, nvvm.addf(b, mean, b.f32(f32_hex(p.eps)), float32, ftz=True), float32, ftz=True)

    def mul(a, c):
        return nvvm.mulf(b, a, c, float32, rnd=rn, ftz=True)

    weighted = [mul(mul(v, rms), g) for v, g in zip(values, gamma)]
    rounded = [v for i in range(0, 32, 2) for v in rounded_pair(b, weighted[i + 1], weighted[i])]
    biased, inverse = e4m3_scale(b, lane_peak(b, rounded), divide=True)
    byte = arith.trunci(b, arith.fptoui(b, biased, float32, int32), int32, int8)
    b.st(byte, offset(offset(scales, row, 32), lane, 1), int8)
    dst = offset(offset(codes, row, 1024), lane, 32)
    ty = vector_type(8, int16)
    for i in (0, 16):
        scaled = [mul(v, inverse) for v in rounded[i:i + 16]]
        pairs = [nvvm.convert_f32x2_to_f8x2(b, scaled[j + 1], scaled[j], rnd=rn,
                                            sat=nvvm.SaturationMode.SATFINITE) for j in range(0, 16, 2)]
        b.st(vector.from_elements(b, pairs, ty), dst, ty, i, alignment=16)
    return b.func("mla_rms_norm_quant")
