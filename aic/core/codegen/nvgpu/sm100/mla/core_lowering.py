"""Physical plans and validation for SM100 MLA partials and reduction."""

import math
from dataclasses import dataclass

from aic.problems.mla.combine import MlaCombineProblem
from aic.problems.mla.core import MlaCoreProblem
from aic.sched.nvgpu.sm100.mla.core import core_schedule, pair_combine_columns, partial_tiles, validate_core_tiles


@dataclass(frozen=True)
class CorePlan:
    problem: MlaCoreProblem
    blocks: int | None
    tiles: int
    top_tiles: int
    paired_reduce: bool = False
    block: tuple = (128, 1, 1)

    @property
    def full_index_tiles(self):
        return self.problem.topk % 64 == 0 and self.problem.window % 64 == 0

    @property
    def grid(self):
        return (self.blocks, 1, 1) if self.blocks else (self.problem.batch, self.tiles, 1)


def lower_partial(p: MlaCoreProblem):
    if any(type(v) is not int for v in (p.batch, p.rows, p.topk, p.window)):
        raise ValueError("expected integer MLA dimensions")
    if not 1 <= p.batch <= 8 or not 1 <= p.rows < 2**31 or min(p.topk, p.window) < 1:
        raise ValueError("invalid MLA dimensions")
    if type(p.scale) is not float or not math.isfinite(p.scale) or not 0 < p.scale <= 1:
        raise ValueError("invalid attention scale")
    top = (p.topk + 63) // 64
    tiles = partial_tiles(p)
    if tiles > 64:
        raise ValueError("MLA Partial supports up to 64 tiles")
    return CorePlan(p, None, tiles, top)


def lower_core(p, blocks=None):
    if blocks is not None and (type(blocks) is not int or not 1 <= blocks <= 296):
        raise ValueError("invalid MLA block budget")
    partial = lower_partial(p)
    tiles, top = partial.tiles, partial.top_tiles
    validate_core_tiles(p)
    workers, paired = core_schedule(p.batch, tiles, blocks)
    return CorePlan(p, workers, tiles, top, paired)


@dataclass(frozen=True)
class CombinePlan:
    problem: MlaCombineProblem
    lane: int
    grid: tuple
    block: tuple
    paired_columns: bool


def lower_combine(problem, lane=0):
    # The largest supported partial has 2**31 elements indexed from zero.
    if (any(type(v) is not int for v in (problem.batch, problem.tiles, problem.heads, problem.width, lane))
            or not 1 <= problem.batch <= 4096 or not 33 <= problem.tiles <= 64 or not 0 <= lane < 32
            or (problem.heads, problem.width) != (16, 512)):
        raise ValueError("MLA combine requires batch 1..4096, 33..64 tiles, 16 heads, width 512 and a valid warp lane")
    return CombinePlan(problem, lane, (problem.batch, problem.heads, problem.width // 128), (64, 1, 1),
                       pair_combine_columns(problem.tiles))
