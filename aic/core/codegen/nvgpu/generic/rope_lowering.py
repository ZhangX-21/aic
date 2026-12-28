"""Bind standalone and normalized RoPE to their vector access widths."""

from dataclasses import dataclass

from aic.core.codegen.layout import contiguous_strides, strides
from aic.core.codegen.nvgpu.common.constraints import require_integers
from aic.core.codegen.nvgpu.generic.operands import RopeMatch
from aic.core.errors import PolyUnsupported


@dataclass(frozen=True)
class RopePlan:
    warps: int
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    alignment: int


def lower_rope(match: RopeMatch, warps: int) -> RopePlan:
    x, freq, pos, out = match.source, match.frequencies, match.positions, match.output
    rows = match.problem.rows
    require_integers(warps, rows)
    if not 1 <= warps <= 32 or not 0 < rows <= 2147483647:
        raise PolyUnsupported("invalid RoPE launch geometry")
    width = 8 if match.problem.norm_eps is not None else 2
    alignment = width * 2
    batch, head, inner = strides(x)
    if (
        inner != 1
        or batch % width
        or head % width
        or x.align < alignment
        or strides(freq) != [64, 1]
        or freq.align < 8
        or strides(pos) != [1]
        or strides(out) != contiguous_strides(out.shape)
        or out.align < alignment
    ):
        raise PolyUnsupported(
            "RoPE needs aligned vectors and dense frequencies, positions and output"
        )
    return RopePlan(warps, ((rows + warps - 1) // warps, 1, 1), (32 * warps, 1, 1), alignment)
