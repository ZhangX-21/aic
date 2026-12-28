"""Decode invariants shared by dispatch and direct instruction binding."""

from aic.core.dtypes import bfloat16, float16
from aic.core.errors import PolyUnsupported
from aic.sched.attention import KV_ROWS


def validate_attention(problem):
    try:
        problem.validate_inputs()
    except (ValueError, OverflowError) as exc:
        raise PolyUnsupported(str(exc)) from exc
    if (any(type(n) is not int for n in (problem.B, problem.H, problem.S))
            or min(problem.B, problem.H, problem.S) <= 0 or problem.H % 16 or problem.S % KV_ROWS
            or problem.dtype not in (bfloat16, float16)):
        raise PolyUnsupported(f"unsupported attention shape or dtype: {problem}")
