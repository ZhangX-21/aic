"""Shared input contracts for sigmoid gates and gated output projections."""
from dataclasses import dataclass


@dataclass(frozen=True)
class GateProjection:
    geometry = None
    rows: int
    quant_in: bool
    outputs: int
    features: int


@dataclass(frozen=True)
class OutputProjection:
    geometry = None
    rows: int
    quant_in: bool
    outputs: int
    features: int


def validate_gated_inputs(problem: GateProjection | OutputProjection):
    """Sigmoid gates consume prequantized codes. Gated outputs quantize the product."""
    if (type(problem.rows) is not int or problem.rows <= 0
            or type(problem.outputs) is not int or problem.outputs <= 0
            or type(problem.features) is not int or problem.features <= 0
            or problem.quant_in is not isinstance(problem, OutputProjection)):
        raise ValueError("invalid gated projection inputs")
    if (problem.outputs, problem.features) != problem.geometry:
        raise ValueError("invalid projection dimensions for this role")
