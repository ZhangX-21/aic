"""MLP Gate/Up and local or reduced Down projections."""
from dataclasses import dataclass


@dataclass(frozen=True)
class GateUpProblem:
    rows: int
    quant_in: bool
    outputs: int = 7168
    features: int = 4096


@dataclass(frozen=True)
class DownProblem:
    rows: int
    quant_in: bool = False
    outputs: int = 4096
    features: int = 3584


@dataclass(frozen=True)
class DownAllReduceProblem(DownProblem):
    """Down with a sum over the specified ranks."""
    world: int = 4

    def __post_init__(self):
        if type(self.world) is not int or self.world <= 0:
            raise ValueError("expected a positive Down rank count")
