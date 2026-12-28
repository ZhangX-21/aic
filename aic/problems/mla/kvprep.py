"""Packed MLA latent, key and rotary rows."""
from dataclasses import dataclass


@dataclass(frozen=True)
class KvPrepProblem:
    tokens: int
    stride: int
    hidden: int
    eps: float
    cache_stride: int
    loc64: bool
    parts: bool
