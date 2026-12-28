"""Select an attention backend from the scheduled instruction."""

from aic.core.dtypes import bfloat16, float16
from aic.core.errors import PolyUnsupported
from aic.sched.attention import schedule_for
from aic.sched.nvgpu.target import resolve_chip

from .constraints import validate_attention


def select_backend(schedule):
    instructions = [attrs.get("op") for op, attrs in schedule.ops if op == "instr"]
    if len(instructions) == 1 and instructions[0] in (f"mma.m16n8k16.{bfloat16}", f"mma.m16n8k16.{float16}"):
        from . import mma_sync

        return mma_sync
    raise PolyUnsupported("unsupported or ambiguous attention instruction")


def lower_schedule(problem, chip=None):
    validate_attention(problem)
    chip = resolve_chip(chip)
    schedule = schedule_for(problem, chip)
    backend = select_backend(schedule)
    return schedule, backend, backend.lower(problem, schedule, chip)


def lower_attention(problem, chip=None):
    schedule, _, plan = lower_schedule(problem, chip)
    return schedule, plan
