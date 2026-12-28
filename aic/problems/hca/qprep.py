"""Single-token HCA normalization and interleaved rotary embedding."""
from dataclasses import dataclass


@dataclass(frozen=True)
class QPrepProblem:
    eps: float = 1e-6
    heads: int = 16
    width: int = 512
    rotary: int = 64
