"""Logical lengths, window size and cache page size for MLA metadata."""
from dataclasses import dataclass


@dataclass(frozen=True)
class MetaProblem:
    rows: int
    lengths: int
    window: int
    page: int
