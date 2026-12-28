from dataclasses import dataclass


@dataclass(frozen=True)
class IndexerKProblem:
    tokens: int
    stride: int
    page: int | None  # None returns dense codes and scales without touching a cache
    eps: float
