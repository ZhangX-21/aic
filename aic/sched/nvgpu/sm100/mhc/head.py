"""Work distribution for hc_head."""

from dataclasses import dataclass

from aic.problems.mhc.head import HcHeadProblem


@dataclass(frozen=True)
class HcHeadSchedule:
    tokens_per_block: int


def hc_head_schedule(problem: HcHeadProblem):
    # Avoid duplicate work on a clamped tile when there are few tokens.
    return HcHeadSchedule(1 if problem.tokens <= 7 else 3)
