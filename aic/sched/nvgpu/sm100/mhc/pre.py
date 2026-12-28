"""Work distribution for mhc_pre."""

from dataclasses import dataclass

from aic.problems.mhc.pre import MhcPreProblem
from aic.sched.nvgpu.target import NvidiaTarget, resolve_chip


@dataclass(frozen=True)
class MhcPreSchedule:
    threads: int
    early_rows: int
    unroll_splits: bool = False
    pdl: bool = False


def mhc_pre_schedule(problem: MhcPreProblem, chip=None):
    medium = (problem.tokens, problem.hidden) == (256, 4096)
    threads = 256 if medium else 128
    while threads > 32 and problem.hidden % (8 * threads):
        threads //= 2
    # A short grid can spend registers to overlap loads with Sinkhorn.
    short = problem.tokens <= 7 and problem.hidden <= 4096
    narrow = problem.hidden == 1024 and 7 < problem.tokens <= 256 and problem.splits == 4
    early = 4 if short or narrow or medium else 2
    unroll = narrow or (problem.tokens == problem.hidden == 1024 and problem.splits == 4)
    target = NvidiaTarget(resolve_chip(chip))
    return MhcPreSchedule(threads, early, unroll, pdl=target.is_sm100)
