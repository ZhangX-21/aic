"""Map the last parallel axes to x, y and z in that order."""

import os
from dataclasses import dataclass

from aic.core.dtypes import bfloat16
from aic.problems.elementwise import ElementwiseProblem
from aic.sched.strategy import vectorization_enabled


@dataclass(frozen=True)
class ElementwiseSchedule:
    axes: tuple[int, ...]
    tiles: tuple[int, int, int]
    width: int
    streaming: bool = False

    def __post_init__(self):
        if isinstance(self.axes, list):
            object.__setattr__(self, "axes", tuple(self.axes))
        if isinstance(self.tiles, list):
            object.__setattr__(self, "tiles", tuple(self.tiles))


def elementwise_schedule(
    problem: ElementwiseProblem, block: tuple[int, int], width: int
) -> ElementwiseSchedule:
    if not vectorization_enabled():
        width = 1
    axes = problem.parallel[-3:][::-1]
    slots = problem.bounds[axes[0]] // width
    if len(axes) == 1:
        tiles = (256, 1, 1)
    elif (
        problem.transposed_input
        and problem.parallel == (0, 1)
        and len(problem.bounds) == 2
        and problem.output_type == bfloat16
        and width == 1
        and tuple(block) == (32, 8)
        and problem.bounds[0] >= 64
        and problem.bounds[1] >= 32
    ):
        # A warp spans eight contiguous rows of the transposed input instead of one.
        tiles = (4, 64, 1)
    else:
        tx = min(block[0], 1 << (slots - 1).bit_length())
        # A short row batch needs no predicated warps beyond its last row.
        ty = min(block[1], problem.bounds[axes[1]])
        tiles = (tx, ty, 1)
    return ElementwiseSchedule(axes, tiles, width, streaming=os.getenv("AIC_LD_HINT", "1") != "0")
