"""One rank's logical payload, before workspace binding or vectorization."""
from dataclasses import dataclass


@dataclass(frozen=True)
class PushProblem:
    world: int
    elements: int
    dtype: str
