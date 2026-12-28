"""Map one head to a warp, with fewer warps per CTA for small grids."""

from aic.problems.rope import RopeProblem


def rope_warps(problem: RopeProblem) -> int:
    return 4 if problem.rows <= 512 else 8
