"""Bind lookup geometry and the vector or scalar access policy."""

from dataclasses import dataclass

from aic.core.codegen.nvgpu.common.constraints import checked_grid
from aic.core.codegen.nvgpu.generic.broadcast import max_contiguous_width
from aic.core.dtypes import bfloat16, int64
from aic.problems.embedding import EmbeddingProblem
from aic.core.codegen.nvgpu.generic.operands import EmbeddingMatch
from aic.core.errors import PolyUnsupported
from aic.sched.nvgpu.common.embedding import EmbeddingSchedule


@dataclass(frozen=True)
class EmbeddingPlan:
    problem: EmbeddingProblem
    schedule: EmbeddingSchedule
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    lanes: int
    alignment: int
    chunks: int
    unroll: int


def lookup_width(match: EmbeddingMatch) -> int:
    _, table, out = match.arrays
    return max_contiguous_width([(table, 0), (out, 0)], match.problem.columns)


def lower_embedding(match: EmbeddingMatch, schedule: EmbeddingSchedule) -> EmbeddingPlan:
    problem = match.problem
    if problem.index_type != int64 or problem.value_type != bfloat16:
        raise PolyUnsupported("invalid embedding types")
    rows = schedule.rows_per_block
    if any(type(n) is not int for n in (rows, schedule.warps_per_row, schedule.width)):
        raise PolyUnsupported("invalid embedding schedule")
    lanes = 32 * schedule.warps_per_row
    width = schedule.width
    if min(rows, problem.rows, problem.tokens, problem.columns) < 1 or problem.copies < 0:
        raise PolyUnsupported("invalid embedding dimensions")
    if lanes < 32 or rows * lanes > 1024:
        raise PolyUnsupported("invalid embedding launch")
    if width not in (1, 2, 4, 8) or problem.columns % width or width > lookup_width(match):
        raise PolyUnsupported("unsafe embedding access width")
    chunks = problem.columns // width
    # Limit live vectors and generated code size for unusually wide tables.
    unroll = chunks // lanes if width == 8 and chunks % lanes == 0 and chunks <= 32 * lanes else 0
    grid = checked_grid(-(-problem.tokens // rows))
    alignment = width * match.arrays[1].elem_bytes()
    return EmbeddingPlan(
        problem, schedule, grid, (lanes * rows, 1, 1), lanes, alignment, chunks, unroll
    )
