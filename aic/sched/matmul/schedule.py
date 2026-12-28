"""Logical matmul geometry, pipeline depth and work scheduling."""

from dataclasses import dataclass

from aic.problems.matmul import MatmulProblem
from aic.core.errors import PolyUnsupported

from .layout import MatmulLayout
from .tiling import MatmulTiling


@dataclass(frozen=True)
class Pipeline:
    stages: int = 1

    def __post_init__(self):
        # Explicit synchronous schedules use zero to disable staging.
        if type(self.stages) is not int or self.stages < 0:
            raise PolyUnsupported("matmul pipeline depth must be a nonnegative integer")


@dataclass(frozen=True)
class WorkDistribution:
    """Work distribution. group_m is the number of tile rows traversed together."""

    split_k: int = 1
    group_m: int = 1
    persistent: bool = False

    def __post_init__(self):
        if type(self.split_k) is not int or type(self.group_m) is not int or type(self.persistent) is not bool:
            raise PolyUnsupported("expected integer split_k and group_m and a boolean persistent flag")
        if min(self.split_k, self.group_m) <= 0:
            raise PolyUnsupported("split_k and group_m must be positive")


@dataclass(frozen=True)
class MatmulGeometry:
    problem: MatmulProblem
    tiling: MatmulTiling
    layout: MatmulLayout = MatmulLayout()
    pipeline: Pipeline = Pipeline()
    distribution: WorkDistribution = WorkDistribution()

    @property
    def compute_shape(self):
        p = self.problem
        return (*self.layout.orient(p.m, p.n), p.k)

    def tile_counts(self, tile):
        """Logical output coverage in compute order, independent of launch geometry."""
        m, n, _ = self.compute_shape
        tm, tn, _ = tile
        return (m + tm - 1) // tm, (n + tn - 1) // tn

    @property
    def block_counts(self):
        return self.tile_counts(self.tiling.block)
