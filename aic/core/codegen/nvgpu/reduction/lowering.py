"""Bind reduction schedules to CUDA templates."""

import math
from dataclasses import dataclass

from aic.core.codegen.nvgpu.common.constraints import checked_grid
from aic.core.dtypes import bfloat16, float16, float32
from aic.problems.reduction import ReductionOp, ReductionProblem
from aic.core.errors import PolyUnsupported
from aic.sched.nvgpu.common.reduction import (
    MAX_REDUCTION_THREADS, ReductionSchedule, softmax_fits,
)


@dataclass(frozen=True)
class RowPlan:
    problem: ReductionProblem
    schedule: ReductionSchedule
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    chunks: int
    iterations: int
    warps: int
    unrolled: bool
    scratch_buffers: int
    static_fold: bool
    compact: bool


@dataclass(frozen=True)
class ColumnPlan:
    problem: ReductionProblem
    schedule: ReductionSchedule
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    chunks: int
    column_lanes: int
    row_groups: int
    rows_per_split: int
    unroll: int

    @property
    def scratch_shape(self):
        return self.block[1], self.column_lanes * self.schedule.width


def lower_reduction(problem: ReductionProblem, schedule: ReductionSchedule, *, legal_width: int):
    shape = problem.shape
    width, threads = schedule.width, schedule.threads
    if not shape or min(shape) <= 0 or problem.axis < 0 or problem.axis not in (len(shape) - 1, len(shape) - 2):
        raise PolyUnsupported("expected positive bounds and a trailing reduction axis")
    if any(type(n) is not int for n in (width, threads, schedule.splits, legal_width)):
        raise PolyUnsupported("reduction requires integer schedule dimensions")
    if width not in (1, 2, 4, 8) or legal_width < 1 or legal_width % width or problem.columns % width:
        raise PolyUnsupported("illegal reduction vector width")
    if problem.output_type != float32 or problem.accumulator_type != float32:
        raise PolyUnsupported("reduction requires f32 accumulation and output")
    softmax = problem.operation is ReductionOp.SOFTMAX
    if softmax:
        if problem.input_types != (float32,):
            raise PolyUnsupported("softmax requires one f32 input")
        if problem.column_reduction or problem.normalize or not softmax_fits(problem.columns):
            raise PolyUnsupported("unsupported fused softmax layout or size")
    types = (float32,) if softmax or problem.column_reduction else (float32, float16, bfloat16)
    if any(t not in types for t in problem.input_types):
        raise PolyUnsupported("unsupported reduction input type")

    chunks = problem.columns // width
    if problem.column_reduction:
        if problem.normalize or threads != 256 or schedule.splits < 1:
            raise PolyUnsupported("column reduction needs a 32x8 block and positive split count")
        lanes = min(32, 1 << (chunks - 1).bit_length())
        groups = threads // lanes
        rows = shape[-2]
        span = -(-rows // (schedule.splits * groups)) * groups
        grid = checked_grid(-(-chunks // lanes), -(-rows // span), math.prod(shape[:-2]))
        unroll = 4 if span >= 4 * groups else 1
        if width == 1 and lanes == 32 and span >= 64 * groups and problem.operation is ReductionOp.SUM:
            unroll = 8
        return ColumnPlan(problem, schedule, grid, (32, 8, 1), chunks, lanes, groups, span, unroll)

    if threads % 32 or not 32 <= threads <= MAX_REDUCTION_THREADS:
        raise PolyUnsupported("row reduction requires full warps within the thread limit")
    parts = schedule.splits
    if parts != 1:
        if (problem.operation is not ReductionOp.SUM or problem.normalize or not 2 <= parts <= 65535
                or chunks % (threads * parts)):
            raise PolyUnsupported("split rows require whole blocks of independent sums")
        chunks //= parts
    iterations = -(-chunks // threads)
    if softmax and iterations * width > 64:
        raise PolyUnsupported("softmax exceeds the per-thread register budget")
    unrolled = problem.normalize and chunks == threads * iterations and iterations <= 8
    rows = math.prod(shape[:-1])
    compact = softmax or rows <= 32 or (unrolled and width == 1)
    return RowPlan(problem, schedule, checked_grid(rows, parts), (threads, 1, 1),
                   chunks, iterations, threads // 32, unrolled, 0 if threads == 32 else (2 if softmax else 1),
                   not softmax and not problem.normalize and iterations <= 32 and width * iterations <= 64, compact)
