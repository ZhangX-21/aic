"""Four-stream BF16 mhc_pre with FP32 accumulation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MhcPreProblem:
    tokens: int
    hidden: int
    splits: int
    rms_eps: float
    pre_eps: float
    sink_eps: float
    post_mult: float
    repeat: int
    norm_eps: float
    fleet: int
