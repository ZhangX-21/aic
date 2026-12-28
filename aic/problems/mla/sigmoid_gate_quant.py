from dataclasses import dataclass


@dataclass(frozen=True)
class GateQuantProblem:
    rows: int
    width: int
    xs: int
    gs: int
