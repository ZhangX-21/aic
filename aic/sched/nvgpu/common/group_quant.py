"""One warp owns a complete packed scale word and its 512 codes."""

import os
from dataclasses import dataclass

from aic.problems.group_quant import GroupQuantProblem


@dataclass(frozen=True)
class GroupQuantSchedule:
    warps: int
    sm100: bool = False
    pdl: bool = False
    # Nonnegative lookahead hint. Only dense SM100 rows with a future row can prefetch.
    prefetch_rows: int = 0


def group_quant_schedule(problem: GroupQuantProblem, *, sm100=False):
    count = problem.tokens * problem.packs
    pdl = sm100
    prefetch = 0
    if sm100:
        from ..sm100.rows import quant_options

        default, pdl, prefetch = quant_options(problem.packs, count)
    else:
        default = min(4, max(1, count))
        if problem.packs == 7 or (problem.packs == 8 and problem.tokens >= 8192):
            default = problem.packs
    return GroupQuantSchedule(int(os.environ.get("AIC_QUANT_WARPS", default)), sm100, pdl, prefetch)
