"""Choose the row tile and per-lane shortlist for warp-based routing."""

from dataclasses import dataclass, field

from aic.problems.split_topk import SplitTopKProblem
from aic.sched.strategy import vectorization_enabled


@dataclass(frozen=True)
class SplitTopKSchedule:
    warps: int
    shortlist: int
    cooperative: bool = False
    vectorized: bool = field(default_factory=vectorization_enabled)


def split_topk_schedule(problem: SplitTopKProblem):
    if problem.experts == 512 and problem.tokens <= 256:
        return SplitTopKSchedule(4, min(problem.k, 8), cooperative=True)
    return SplitTopKSchedule(1 if problem.tokens <= 256 else 4, min(problem.k, 8))
