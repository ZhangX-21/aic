"""Validate and emit the two-stage MMA decode implementation."""

from dataclasses import dataclass

from aic.problems.attention import AttentionProblem
from aic.core.errors import PolyUnsupported
from aic.sched.attention import plan_of
from aic.sched.nvgpu.common.attention import KV_ROWS, fits_shared_memory
from aic.sched.nvgpu.target import resolve_chip

from .constraints import validate_attention


@dataclass(frozen=True)
class AttentionPlan:
    problem: AttentionProblem
    heads: int
    stages: int
    splits: int
    chip: str

    @property
    def workspace_elements(self):
        """FP32 partial outputs followed by the per-row maximum and denominator."""
        rows = self.problem.B * self.splits * self.problem.H
        return rows * 512, rows * 2

    @property
    def workspace_bytes(self):
        return sum(self.workspace_elements) * 4


def lower(problem, sched, chip):
    validate_attention(problem)
    chip = resolve_chip(chip)
    heads, stages, splits, dt = plan_of(sched)
    if (dt != problem.dtype or not 0 < heads <= 64 or heads % 16 or problem.H % heads
            or not 2 <= stages <= (2 if heads == 64 else 3) or splits <= 0):
        raise PolyUnsupported("attention schedule incompatible with decode inputs")
    if not fits_shared_memory(heads, stages, chip):
        raise PolyUnsupported("attention schedule exceeds shared memory per block")
    tiles = problem.S // KV_ROWS
    per_split = -(-tiles // splits)
    actual = -(-tiles // per_split)
    # The grid and element offsets are encoded as 32-bit integers.
    if (problem.B > 65535 or problem.H > 65535
            or problem.B * max(problem.S * 576, problem.H * 576, actual * problem.H * 512) >= 2**31):
        raise PolyUnsupported("attention exceeds grid or indexing limits")
    return AttentionPlan(problem, heads, stages, actual, chip)


def emit(plan):
    from ..sm80.mla import combine_kernel, main_kernel

    p = plan.problem
    main = main_kernel(p.B, p.H, p.S, p.dtype, plan.heads // 16, plan.stages, plan.splits, p.scale, chip=plan.chip)
    return main, combine_kernel(p.B, p.H, plan.splits, p.dtype, chip=plan.chip)
