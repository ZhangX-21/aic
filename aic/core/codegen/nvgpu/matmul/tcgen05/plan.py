"""Validated geometry and schedule for a TMA-backed product."""

from dataclasses import dataclass

from aic.problems.matmul import MatmulProblem
from aic.sched.nvgpu.common.schedule import Tcgen05Schedule
from aic.sched.nvgpu.sm100.matmul.persistent import PersistentWaves

from .storage import PairStorage


@dataclass(frozen=True)
class SingleStorage:
    a_bytes: int
    stage_bytes: int
    slots: int
    scratch: int
    smem: int


@dataclass(frozen=True)
class Tcgen05Plan:
    problem: MatmulProblem
    schedule: Tcgen05Schedule
    storage: SingleStorage | PairStorage
    grid: tuple[int, int, int]
    waves: PersistentWaves | None = None
