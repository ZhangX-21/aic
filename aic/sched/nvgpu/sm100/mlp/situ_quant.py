"""Schedule complete MXFP8 groups within each warp."""

from dataclasses import dataclass

from aic.core.errors import PolyUnsupported
from aic.problems.mlp.situ_quant import SituQuantProblem


@dataclass(frozen=True)
class SituQuantSchedule:
    warps: int


def validate_situ(problem: SituQuantProblem):
    try:
        problem.validate()
    except ValueError as exc:
        raise PolyUnsupported(str(exc)) from exc
    if problem.rows > 8 or problem.hidden != 3584:
        raise PolyUnsupported("SiTU MXFP8 requires 1..8 tokens and 3584 hidden columns")


def situ_quant_schedule(problem: SituQuantProblem):
    validate_situ(problem)
    return SituQuantSchedule(8)
