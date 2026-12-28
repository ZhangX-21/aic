"""MLA BF16 batched projection geometry."""
from dataclasses import dataclass


@dataclass(frozen=True)
class MlaBmmProblem:
    tokens: int
    heads: int
    k: int
    n: int
    head_stride: int
