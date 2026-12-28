from dataclasses import dataclass


@dataclass(frozen=True)
class WoAProblem:
    groups: int
    n: int
    k: int
    tokens: int
    stride: int = 4096
