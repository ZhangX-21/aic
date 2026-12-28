"""Physical matrix orders and the mapping between logical and compute axes."""

from dataclasses import dataclass
from enum import Enum


class Layout(Enum):
    ROW_MAJOR = "row_major"
    COLUMN_MAJOR = "column_major"

    def strides(self, rows, cols):
        return (cols, 1) if self is Layout.ROW_MAJOR else (1, rows)

    @property
    def transpose(self):
        return Layout.COLUMN_MAJOR if self is Layout.ROW_MAJOR else Layout.ROW_MAJOR


@dataclass(frozen=True)
class MatmulLayout:
    a: Layout = Layout.ROW_MAJOR
    b: Layout = Layout.ROW_MAJOR
    c: Layout = Layout.ROW_MAJOR
    swap_ab: bool = False

    def orient(self, first, second):
        """Map either way between C = A B and Cᵀ = Bᵀ Aᵀ without copying data."""
        return (second, first) if self.swap_ab else (first, second)

    @property
    def compute_orders(self):
        if self.swap_ab:
            return self.b.transpose, self.a.transpose, self.c.transpose
        return self.a, self.b, self.c
