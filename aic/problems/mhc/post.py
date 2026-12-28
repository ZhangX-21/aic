"""FP32 residual mixing followed by a single BF16 rounding."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MhcPostProblem:
    tokens: int
    streams: int
    hidden: int
