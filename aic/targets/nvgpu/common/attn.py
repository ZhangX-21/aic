"""Compatibility entry points for the original dictionary-based attention API."""

from dataclasses import asdict

from aic.targets.nvgpu.attention.program import AttnProgram as DecodeProgram
from aic.problems.attention import AttentionProblem
from aic.targets.nvgpu.common.attention import match_attention as match_problem
from aic.sched.attention import plan_of, schedule_for as select_schedule

__all__ = ["AttnProgram", "match_attention", "schedule_for", "plan_of"]


def match_attention(prog):
    return asdict(match_problem(prog))


def schedule_for(info):
    return select_schedule(AttentionProblem(**info))


class AttnProgram(DecodeProgram):
    def __init__(self, info, dump_dir=None):
        self.info = info
        super().__init__(AttentionProblem(**info), dump_dir)
