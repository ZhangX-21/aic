"""Generated reduction and the launch geometry chosen by lowering."""

from dataclasses import dataclass
from typing import Protocol

from .lowering import ColumnPlan, RowPlan


@dataclass(frozen=True)
class ReductionKernel:
    name: str
    text: str
    plan: RowPlan | ColumnPlan


class ReductionBody(Protocol):
    """Bound scalar computation and memory operations for one kernel builder."""

    def load(self, point): ...
    def fold(self, accumulator, inputs): ...
    def write(self, point, total): ...


class NormalizationBody(ReductionBody, Protocol):
    """Additional callbacks for row normalization with optional register reuse."""

    def norm_inputs(self, point, loaded=None): ...
    def finish(self, total): ...
    def normalize(self, point, value, inputs): ...
