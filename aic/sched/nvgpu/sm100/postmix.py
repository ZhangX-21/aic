"""Trade mix reuse for independent column groups on short grids."""

from dataclasses import dataclass

from aic.problems.postmix import PostmixProblem


@dataclass(frozen=True)
class PostmixSchedule:
    column_tiles: int
    stages: int
    min_blocks: int
    head_tiles: int = 1
    direct_store: bool = False
    pdl: bool = False


def postmix_schedule(problem: PostmixProblem):
    if problem.heads == 64:
        if problem.tokens <= 8:
            return PostmixSchedule(4, 1, 2, head_tiles=2, direct_store=True, pdl=True)
        if problem.tokens <= 128:
            return PostmixSchedule(4, 1, 4, pdl=True)
        if problem.tokens <= 256:
            return PostmixSchedule(1, 2, 2, pdl=True)
    return PostmixSchedule(1, 2, 4)
