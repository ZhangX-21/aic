from dataclasses import dataclass


@dataclass(frozen=True)
class HcaPostmixProblem:
    tokens: int
    groups: int
    group_major: bool
