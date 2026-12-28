"""Static BF16 latent row layout."""
from dataclasses import dataclass


@dataclass(frozen=True)
class NormQuantProblem:
    rows: int
    width: int
    stride: int
    eps: float
