"""BF16 two-feature sigmoid routing with FP32 scores and per-expert scaling."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SplitTopKProblem:
    tokens: int
    experts: int
    k: int
    renormalize: bool
