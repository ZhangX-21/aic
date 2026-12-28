"""Column tiling for the residual update."""

import os
from dataclasses import dataclass

from aic.problems.mhc.post import MhcPostProblem
from aic.sched.nvgpu.target import NvidiaTarget, resolve_chip


@dataclass(frozen=True)
class MhcPostSchedule:
    threads: int
    pdl: bool = False


def mhc_post_schedule(problem: MhcPostProblem, chip=None):
    default = 64 if problem.tokens <= 7 and problem.hidden == 1024 else 128
    target = NvidiaTarget(resolve_chip(chip))
    return MhcPostSchedule(int(os.getenv("AIC_MHC_THREADS", default)), pdl=target.is_sm100)
