"""SiTU and per-group MXFP8 conversion with the BF16 rounding boundary."""

from dataclasses import dataclass

from aic.core.codegen.dtypes import GLOBAL_PTR, bfloat16, float32, index, int8, int16, int32, int64
from aic.core.codegen.nvgpu.common.intrinsics import ceil_ftz, ftz_max, ftz_min, rcp_rn
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.packing import round_bf16
from aic.core.dialects import arith, llvm_intrinsics, math, nvvm
from aic.core.dialects.arith import ICmp
from aic.problems.mlp.situ_quant import SituQuantProblem
from aic.sched.nvgpu.sm100.mlp.situ_quant import situ_quant_schedule


@dataclass(frozen=True)
class SituQuantPlan:
    problem: SituQuantProblem
    grid: tuple[int, int, int]
    block: tuple[int, int, int]


def lower_situ_quant(problem):
    schedule = situ_quant_schedule(problem)
    groups = problem.rows * (problem.hidden // 32)
    return SituQuantPlan(problem, (groups // schedule.warps, 1, 1), (32 * schedule.warps, 1, 1))


def situ_activation(b, gate, up, *, fast=False):
    def tanh(x):
        if fast:
            return llvm_intrinsics.tanh(b, x, float32, fastmath=arith.FastMathFlags.AFN)
        return math.tanh(b, x, float32)

    def mul(left, right):
        # The fast ERNIE activation flushes FP32 subnormals before BF16 rounding.
        return nvvm.mulf(b, left, right, float32, rnd=nvvm.FPRoundingMode.RN, ftz=fast)

    capped = tanh(mul(gate, b.f32(0.25)))
    reciprocal = nvvm.rcp_approx_ftz_f if fast else rcp_rn
    exp = nvvm.ex2(b, mul(gate, b.f32(-1.4426950408889634)), float32, ftz=True)
    sigmoid = reciprocal(b, arith.addf(b, b.f32(1.0), exp, float32))
    activated = mul(mul(b.f32(4.0), capped), sigmoid)
    linear = mul(b.f32(25.0), tanh(mul(up, b.f32(0.04))))
    return round_bf16(b, mul(activated, linear))


def emit_situ_quant(plan):
    problem = plan.problem
    b = KernelBuilder([GLOBAL_PTR] * (4 if problem.return_activation else 3))
    source, codes, scales, *activation = b.args
    thread = arith.addi(b, arith.muli(b, b.block_x_index(), plan.block[0], index), b.thread_x_index(), index)
    row = arith.divui(b, thread, problem.hidden, index)
    gate_index = arith.addi(b, thread, arith.muli(b, row, problem.hidden, index), index)

    def address(pointer, offset):
        return b.global_ptr(arith.addi(b, b.ptr_to_i64(pointer), arith.cast(b, offset, int64), int64))

    def load(column):
        ptr = address(source, arith.muli(b, column, 2, index))
        return arith.extf(b, b.ld(ptr, bfloat16), bfloat16, float32)

    value = situ_activation(b, load(gate_index), load(arith.addi(b, gate_index, problem.hidden, index)), fast=problem.fast_activation)
    if activation:
        ptr = address(activation[0], arith.muli(b, thread, 2, index))
        b.st(arith.truncf(b, value, float32, bfloat16), ptr, bfloat16)

    magnitude = ftz_max(b, math.absf(b, value, float32), b.f32("1.0e-10"))
    maximum = nvvm.redux_sync(b, nvvm.ReductionKind.FMAX, magnitude, b.i32(-1), float32)
    scale = nvvm.divf(b, maximum, b.f32(448.0), float32, approx=True, ftz=True)
    exponent = ceil_ftz(b, nvvm.log2(b, scale, float32, ftz=True))
    biased = nvvm.addf(b, exponent, b.f32(127.0), float32, ftz=True)
    biased = ftz_min(b, ftz_max(b, biased, b.f32(0.0)), b.f32(254.0))
    inverse = nvvm.ex2(b, nvvm.subf(b, b.f32(127.0), biased, float32, ftz=True), float32, ftz=True)
    scaled = nvvm.mulf(b, value, inverse, float32, rnd=nvvm.FPRoundingMode.RN, ftz=True)
    clipped = ftz_max(b, scaled, b.f32(-448.0))
    pair = nvvm.convert_f32x2_to_f8x2(b, clipped, clipped, rnd=nvvm.FPRoundingMode.RN, sat=nvvm.SaturationMode.SATFINITE)
    b.st(arith.trunci(b, pair, int16, int8), address(codes, thread), int8)

    def store_scale():
        group = arith.divui(b, thread, 32, index)
        byte = arith.trunci(b, arith.fptoui(b, biased, float32, int32), int32, int8)
        b.st(byte, address(scales, group), int8)

    lane = arith.remui(b, thread, 32, index)
    b.if_(arith.cmpi(b, ICmp.EQ, lane, 0, index), store_scale)
    return b.func("situ_mxfp8")
