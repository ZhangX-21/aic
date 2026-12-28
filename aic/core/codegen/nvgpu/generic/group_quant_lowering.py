"""Validate GroupQuant buffers and bind the launch geometry."""

from dataclasses import dataclass

from aic.core.codegen.layout import strides
from aic.core.codegen.nvgpu.common.constraints import require_flags, require_integers
from aic.problems.group_quant import GroupQuantProblem, scale_strides
from aic.core.codegen.nvgpu.generic.operands import GroupQuantMatch
from aic.core.errors import PolyUnsupported
from aic.sched.nvgpu.common.group_quant import GroupQuantSchedule


@dataclass(frozen=True)
class GroupQuantPlan:
    problem: GroupQuantProblem
    schedule: GroupQuantSchedule
    code_stride: int
    scale_pitch_bytes: int
    prefetch_rows: int
    grid: tuple[int, int, int]
    block: tuple[int, int, int]


def lower_group_quant(match: GroupQuantMatch, schedule: GroupQuantSchedule) -> GroupQuantPlan:
    problem, x, q = match.problem, match.source, match.codes
    warps = schedule.warps
    require_integers(warps, schedule.prefetch_rows, problem.tokens, problem.columns)
    require_flags(schedule.sm100, schedule.pdl)
    count = problem.tokens * problem.packs
    if not 1 <= warps <= 32 or not 0 < count <= 2147483647 or problem.columns % 512:
        raise PolyUnsupported("invalid group quantization shape or warp count")
    if match.scales.is_arg and tuple(strides(match.scales)) != scale_strides(problem.tokens):
        raise PolyUnsupported("group quantization needs padded column-major scales")
    xs, qs = strides(x), strides(q)
    if xs[1] != 1 or qs[1] != 1 or xs[0] % 8 or qs[0] % 16 or x.align < 16 or q.align < 16:
        raise PolyUnsupported(
            "group_quant_ue8m0 needs unit-stride rows with 16-byte aligned row starts"
        )
    pitch_bytes = scale_strides(problem.tokens)[1] * 4
    ahead = schedule.prefetch_rows
    if ahead < 0:
        raise PolyUnsupported("group quantization prefetch distance cannot be negative")
    if not schedule.sm100 or xs[0] != problem.columns or ahead >= problem.tokens:
        ahead = 0
    return GroupQuantPlan(problem, schedule, qs[0], pitch_bytes, ahead,
                          (-(-count // warps), 1, 1), (warps * 32, 1, 1))
