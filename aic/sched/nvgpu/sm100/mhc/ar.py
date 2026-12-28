"""Resident cluster scheduling for the fused mHC junction."""
from dataclasses import dataclass

from aic.problems.mhc.ar import HIDDEN, MhcProblem

MAX_TOKENS = 7
CLUSTER = 16
COLS = HIDDEN // CLUSTER


@dataclass(frozen=True)
class MhcSchedule:
    extra_warp: bool


def supports_tokens(tokens):
    return type(tokens) is int and 1 <= tokens <= MAX_TOKENS


def supports_mhc(problem: MhcProblem):
    return (supports_tokens(problem.tokens) and type(problem.world) is int and 0 <= problem.world <= 8
            and type(problem.comb_logits) is bool and type(problem.return_logits) is bool)


def resident(tokens, props):
    from aic.sched.nvgpu.target import supports_sm100_decode

    return supports_sm100_decode((props.major, props.minor)) and props.multi_processor_count >= tokens * CLUSTER


def mhc_schedule(problem: MhcProblem):
    """A ninth warp handles exchange or Sinkhorn. Eight rows lose to HALOps."""
    if not supports_mhc(problem):
        return None
    extra = problem.world > 0 or problem.comb_logits or not problem.return_logits
    return MhcSchedule(extra)
