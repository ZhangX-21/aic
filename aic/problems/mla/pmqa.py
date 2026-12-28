from dataclasses import dataclass


@dataclass(frozen=True)
class PmqaProblem:
    rows: int
    width: int
    table_stride: int
    out_stride: int
