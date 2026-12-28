"""Dispatch decode projections by problem type and cap the worker grid."""
from dataclasses import replace
from functools import partial

from aic.problems.hca.projection import GateProblem, QUpProblem, WoBProblem
from aic.problems.mla.projection import MlaProjectionProblem, TailGateProblem, TailOutputProblem
from aic.problems.mlp.projection import DownProblem, GateUpProblem
from aic.core.errors import PolyUnsupported
from ..hca.projection import gated_schedule, q_up_schedule, validate_q_up
from ..mla.projection import mla_schedule, tail_schedule, validate_mla_role
from ..mlp.down import down_schedule, validate_down
from ..mlp.gate_up import gate_up_schedule, validate_gate_up
from .schedule import validate_gated


def _projection_policy(problem, rolled):
    """Pair each role's input check with its checked schedule factory."""
    if type(rolled) is not bool or (rolled and not isinstance(problem, MlaProjectionProblem)):
        raise PolyUnsupported("phase loop requires an MLA output projection")
    if isinstance(problem, MlaProjectionProblem):
        return validate_mla_role, partial(mla_schedule, rolled=rolled)
    if isinstance(problem, (TailGateProblem, TailOutputProblem)):
        return validate_gated, tail_schedule
    if isinstance(problem, (GateProblem, WoBProblem)):
        return validate_gated, gated_schedule
    if isinstance(problem, QUpProblem):
        return validate_q_up, q_up_schedule
    if isinstance(problem, DownProblem):
        return validate_down, down_schedule
    if isinstance(problem, GateUpProblem):
        return validate_gate_up, gate_up_schedule
    raise PolyUnsupported("unsupported projection problem")


def validate_projection_problem(problem, *, rolled=False):
    """Check eligibility for an explicit schedule without choosing a tile."""
    validate, _ = _projection_policy(problem, rolled)
    validate(problem)


def projection_schedule(problem, *, rolled=False, sm_budget=None):
    _, choose = _projection_policy(problem, rolled)
    schedule = choose(problem)
    if sm_budget is not None:
        if type(sm_budget) is not int or sm_budget < 1:
            raise PolyUnsupported("invalid SM budget")
        schedule = replace(schedule, grid=min(schedule.grid, sm_budget))
    return schedule
