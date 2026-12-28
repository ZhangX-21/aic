from dataclasses import dataclass


@dataclass(frozen=True)
class QkProblem:
    keys: int
    heads: int
    width: int
