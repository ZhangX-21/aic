"""MLA queries, packed cache and two contiguous index lists."""
from dataclasses import dataclass


@dataclass(frozen=True)
class MlaCoreProblem:
    batch: int
    rows: int
    topk: int
    window: int
    scale: float
