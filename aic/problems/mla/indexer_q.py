from dataclasses import dataclass


@dataclass(frozen=True)
class IndexerQProblem:
    tokens: int
    heads: int
    stride: int
    scale: float
