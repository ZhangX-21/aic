"""Logical reduction after graph matching, independent of CUDA launch geometry."""

from dataclasses import dataclass
from enum import Enum, auto

from aic.core.dtypes import float32


class ReductionOp(Enum):
    SUM = auto()
    MAXIMUM = auto()
    SOFTMAX = auto()


@dataclass(frozen=True)
class ReductionProblem:
    shape: tuple[int, ...]
    axis: int
    operation: ReductionOp
    input_types: tuple[str, ...]
    output_type: str
    normalize: bool = False
    accumulator_type: str = float32

    def __post_init__(self):
        if type(self.shape) is not tuple or any(type(v) is not int for v in self.shape):
            raise TypeError("expected a tuple of integer extents")
        if type(self.input_types) is not tuple or any(type(v) is not str for v in self.input_types):
            raise TypeError("expected a tuple of scalar type names")
        if not isinstance(self.operation, ReductionOp):
            raise TypeError("expected a ReductionOp")

    @property
    def columns(self):
        return self.shape[-1]

    @property
    def column_reduction(self):
        return self.axis == len(self.shape) - 2
