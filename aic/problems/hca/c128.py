from dataclasses import dataclass


@dataclass(frozen=True)
class C128Problem:
    compress: int
    write: int


@dataclass(frozen=True)
class NormStoreProblem:
    rows: int
    ratio: int
    page_bits: int
    eps: float
