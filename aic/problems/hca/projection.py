"""HCA query expansion, sigmoid gate and output."""
from dataclasses import dataclass

from aic.problems.projection import GateProjection, OutputProjection


@dataclass(frozen=True)
class QUpProblem:
    """Prequantized HCA query expansion into sixteen heads of width 512."""
    rows: int
    quant_in: bool = False
    outputs: int = 8192
    features: int = 1024


@dataclass(frozen=True)
class GateProblem(GateProjection):
    rows: int
    quant_in: bool = False
    geometry = (2048, 1024)
    outputs: int = geometry[0]
    features: int = geometry[1]


@dataclass(frozen=True)
class WoBProblem(OutputProjection):
    rows: int
    quant_in: bool = True
    geometry = (4096, 2048)
    outputs: int = geometry[0]
    features: int = geometry[1]
