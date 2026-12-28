"""Four-stream BF16 hc_head with FP32 accumulation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class HcHeadProblem:
    tokens: int
    hidden: int
    norm_eps: float
    hc_eps: float
