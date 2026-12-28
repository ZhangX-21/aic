from dataclasses import dataclass


@dataclass(frozen=True)
class KvGateProblem:
    t: int
    n: int
    k: int
    stride: int
