from dataclasses import dataclass


@dataclass(frozen=True)
class PagedTopkProblem:
    rows: int
    width: int
    score_stride: int
    table_stride: int
