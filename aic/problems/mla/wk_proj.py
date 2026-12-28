from dataclasses import dataclass


@dataclass(frozen=True)
class WkProblem:
    m: int
    n: int
    k: int
    stride: int
