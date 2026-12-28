"""Logical dimensions and element types before scheduling."""

from dataclasses import dataclass

from aic.core.dtypes import float32


@dataclass(frozen=True)
class MatmulProblem:
    m: int
    n: int
    k: int
    dtype_a: str = float32
    dtype_b: str = float32
    dtype_acc: str = float32
    dtype_out: str = float32

    def __post_init__(self):
        if min(self.m, self.n, self.k) < 0:
            raise ValueError("matrix dimensions cannot be negative")

    @property
    def buffer_shapes(self):
        return (self.m, self.k), (self.k, self.n), (self.m, self.n)
