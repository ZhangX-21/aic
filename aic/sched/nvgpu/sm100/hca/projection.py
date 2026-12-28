"""SM100 HCA projection policy."""
from aic.problems.hca.projection import GateProblem, QUpProblem, WoBProblem
from aic.core.errors import PolyUnsupported
from ..projection.schedule import ProjectionSchedule, supports_projection_rows, validate_gated


def validate_q_up(problem: QUpProblem):
    if (not supports_projection_rows(problem.rows) or problem.quant_in is not False
            or type(problem.outputs) is not int or type(problem.features) is not int
            or (problem.outputs, problem.features) != (8192, 1024)):
        raise PolyUnsupported("Q Up requires 1..8 MXFP8 rows and an 8192 by 1024 weight")


def q_up_schedule(problem: QUpProblem):
    validate_q_up(problem)
    # Four splits preserve the HALOps accumulation order at the HCA SM budget.
    return ProjectionSchedule(128, 4, tile_rows=32, split_k=4)


def gated_schedule(problem: GateProblem | WoBProblem):
    validate_gated(problem)
    tile_rows = 16 if isinstance(problem, GateProblem) else 32
    return ProjectionSchedule(128, 4, tile_rows=tile_rows, split_k=4)


def supports_query_budget(sms, total):
    """The validated HCA split reserves the remaining SMs for concurrent work."""
    return type(sms) is int and 0 < sms == total * 15 // 19
