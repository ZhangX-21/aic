"""SM100 MLP gate up policy."""
from aic.problems.mlp.projection import GateUpProblem
from aic.core.errors import PolyUnsupported
from ..projection.schedule import ProjectionSchedule, supports_projection_rows


def validate_gate_up(problem: GateUpProblem):
    if (not supports_projection_rows(problem.rows) or type(problem.quant_in) is not bool
            or type(problem.outputs) is not int or type(problem.features) is not int
            or (problem.outputs, problem.features) != (7168, 4096)):
        raise PolyUnsupported("Gate/Up requires 1..8 tokens and a 7168 by 4096 weight")


def gate_up_schedule(problem: GateUpProblem):
    validate_gate_up(problem)
    return ProjectionSchedule(150, 3 if problem.quant_in and problem.rows >= 5 else 4)
