"""Gather rows of a table, optionally materializing a copy axis."""

from dataclasses import dataclass


@dataclass(frozen=True)
class EmbeddingProblem:
    rows: int
    tokens: int
    columns: int
    copies: int  # zero denotes a rank-two output
    index_type: str
    value_type: str
