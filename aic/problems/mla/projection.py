"""MLA role geometries and tail projections."""
from dataclasses import dataclass
from types import MappingProxyType

from aic.problems.projection import GateProjection, OutputProjection


MLA_SHAPES = MappingProxyType({
    "qkv_a": (1600, 4096),
    "wq_b": (8192, 1024),
    "q_b": (4096, 1024),
    "gate": (4096, 1024),
    "oproj": (4096, 4096),
})


@dataclass(frozen=True)
class MlaProjectionProblem:
    """Prequantized FP8 inputs and raw BF16 outputs, including the gate logits."""
    rows: int
    role: str
    outputs: int
    features: int
    quant_in = False


@dataclass(frozen=True)
class TailGateProblem(GateProjection):
    quant_in: bool = False
    geometry = (4096, 1024)
    outputs: int = geometry[0]
    features: int = geometry[1]


@dataclass(frozen=True)
class TailOutputProblem(OutputProjection):
    quant_in: bool = True
    geometry = (4096, 4096)
    outputs: int = geometry[0]
    features: int = geometry[1]
