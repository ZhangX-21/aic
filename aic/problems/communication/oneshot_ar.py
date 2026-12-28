"""Dense BF16 rank-local input of a multicast sum."""
from dataclasses import dataclass


@dataclass(frozen=True)
class OneShotProblem:
    rows: int
    width: int
    world: int
