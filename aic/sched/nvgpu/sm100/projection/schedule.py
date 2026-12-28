"""Shared SM100 decode projection constraints and candidate geometry."""
from dataclasses import dataclass

from aic.problems.projection import validate_gated_inputs
from aic.core.errors import PolyUnsupported


@dataclass(frozen=True)
class ProjectionSchedule:
    grid: int
    stages: int
    tile_rows: int = 16
    split_k: int = 8
    rolled: bool = False


def supports_projection_rows(rows):
    return type(rows) is int and 1 <= rows <= 8


def validate_gated(problem):
    try:
        validate_gated_inputs(problem)
    except ValueError as exc:
        raise PolyUnsupported(str(exc)) from exc
    if not supports_projection_rows(problem.rows):
        raise PolyUnsupported("Gated projections require 1..8 rows")
