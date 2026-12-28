"""SM100 MLP down policy."""
from aic.problems.mlp.projection import DownAllReduceProblem, DownProblem
from aic.core.errors import PolyUnsupported
from ..projection.schedule import ProjectionSchedule, supports_projection_rows


DOWN_WORLD = 4


def validate_down(problem: DownProblem):
    if isinstance(problem, DownAllReduceProblem) and problem.world != DOWN_WORLD:
        raise PolyUnsupported("SM100 Down all-reduce requires four ranks")
    if (not supports_projection_rows(problem.rows) or type(problem.quant_in) is not bool
            or type(problem.outputs) is not int or type(problem.features) is not int
            or (problem.outputs, problem.features) != (4096, 3584)):
        raise PolyUnsupported("Down requires 1..8 tokens and a 4096 by 3584 weight")


def down_schedule(problem: DownProblem):
    validate_down(problem)
    return ProjectionSchedule(128, 8, tile_rows=32, split_k=2)
