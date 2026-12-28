"""SM100 MLA projection policy."""
from aic.core.errors import PolyUnsupported
from aic.problems.mla.projection import MLA_SHAPES, TailGateProblem, TailOutputProblem
from ..projection.schedule import ProjectionSchedule, validate_gated


def validate_mla_role(problem):
    if type(problem.role) is not str or problem.role not in MLA_SHAPES:
        raise PolyUnsupported("unknown MLA projection role")


def mla_schedule(problem, *, rolled=False):
    """Choose a candidate. The physical ABI is checked by Lowering."""
    validate_mla_role(problem)
    if problem.role == "qkv_a":
        return ProjectionSchedule(100, 4, rolled=rolled)
    return ProjectionSchedule(128, 4, 32, 4, rolled=rolled)


def tail_schedule(problem: TailGateProblem | TailOutputProblem):
    validate_gated(problem)
    stages = 4
    if isinstance(problem, TailOutputProblem):
        stages = 3 if problem.rows == 6 else 2
    return ProjectionSchedule(128, stages, tile_rows=32, split_k=4)
