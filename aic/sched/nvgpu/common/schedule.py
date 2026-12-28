"""CUDA scheduling decisions consumed by codegen after target selection."""

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType

from aic.sched.strategy import vectorization_enabled

Tile = tuple[int, int, int, int, int]


def _simt_flags():
    return frozenset(filter(None, os.getenv("AIC_MM_OPT", "").split(",")))


def _mma_options(explicit):
    """Snapshot legacy environment options once. Schedule attributes have priority."""
    options = dict(explicit)
    options.setdefault("allow_vector_store", vectorization_enabled())
    flags = {"ldmatrix": "LDM", "multistage": "MS", "mbar": "MBAR", "frag_pipe": "PIPE",
             "asmcp": "ASMCP", "rna": "RNA", "rtstride": "RTSTRIDE", "uroff": "UROFF"}
    if "pad_a" not in explicit and "pad_b" not in explicit:
        flags["swizzle"] = "SWZ"
    for option, suffix in flags.items():
        value = os.getenv("AIC_TC_" + suffix)
        if value is not None and option not in options:
            if value not in ("0", "1"):
                raise ValueError(f"AIC_TC_{suffix} must be 0 or 1")
            options[option] = value == "1"
    for option, suffix in (("bar_group", "BAR_GROUP"), ("group_m", "GROUP"), ("stages", "STAGES"),
                           ("round_at", "ROUND_AT"), ("rna_mode", "RNA_MODE"), ("map2", "MAP2")):
        value = os.getenv("AIC_TC_" + suffix)
        if value is not None and option not in options:
            options[option] = int(value) if option in ("bar_group", "group_m", "stages") else value
    for option, suffix in (("debug_clock", "CLOCK"), ("debug_no_zfill", "NOZFILL"), ("debug_no_copy", "NOCOPY")):
        value = os.getenv("AIC_DBG_" + suffix)
        if value is not None and option not in options:
            if value not in ("0", "1"):
                raise ValueError(f"AIC_DBG_{suffix} must be 0 or 1")
            options[option] = value == "1"
    return options


@dataclass(frozen=True)
class SimtSchedule:
    """Block MNK and per-thread MN. Explicit staging overrides legacy SIMT flags."""

    tile: Tile
    stages: int | None = None
    pad_a: int = 0
    odd_row_xor: int = 0
    wrap_prefetch: bool = False
    vector_load: bool = False
    column_group: int | None = None
    fma_group: int | None = None
    group_m: int = 1
    k_slices: int = 1
    swap_ab: bool = False
    parts: int = 1
    fold_zero: bool = True
    async_b: bool = False
    paired_rows: bool = False
    pad_inputs: bool = False
    fragment_prefetch: bool = False
    peel_tail: bool = False
    vector_reduce: bool = False
    stage_a_ahead: int = 0
    flags: frozenset[str] = field(default_factory=_simt_flags)

    def __post_init__(self):
        if isinstance(self.tile, list):
            object.__setattr__(self, "tile", tuple(self.tile))
        if isinstance(self.flags, set):
            object.__setattr__(self, "flags", frozenset(self.flags))


@dataclass(frozen=True)
class MmaSyncSchedule:
    """Block MNK and warp counts MN. Options also carry explicit schedule IR attributes."""

    tile: Tile
    options: Mapping[str, object] = field(default_factory=dict)
    parts: int = 1
    fold_zero: bool = True

    def __post_init__(self):
        if isinstance(self.tile, list):
            object.__setattr__(self, "tile", tuple(self.tile))
        object.__setattr__(self, "options", MappingProxyType(_mma_options(self.options)))


@dataclass(frozen=True)
class SingleCtaSchedule:
    """One TF32 tile per CTA or cooperating CTA pair with a statically unrolled K loop."""

    block_n: int
    stages: int
    k_group: int
    parts: int = 1
    fold_zero: bool = True
    pad_inputs: bool = False
    producer_warp: int = 0
    paired_cta: bool = False
    block_m: int = 128
    leading_empty_stages: int = 0
    elect_lane: bool = False


@dataclass(frozen=True)
class PersistentSchedule:
    """Persistent pair of CTAs computing a 256-row TF32 output tile."""

    pairs: int
    stages: int
    parts: int = 1
    fold_zero: bool = True
    full_cycles: bool = False
    multicast_b: bool = False
    fast_wait: bool = True
    block_n: int = 256
    group_m: int = 8


Tcgen05Schedule = PersistentSchedule | SingleCtaSchedule
MatmulSchedule = SimtSchedule | MmaSyncSchedule | Tcgen05Schedule


def padded_problem(problem, schedule):
    """Use aligned rows and complete K stages in a temporary workspace."""
    if isinstance(schedule, SimtSchedule) and schedule.peel_tail:
        return replace(problem, m=math.ceil(problem.m / 32) * 32, n=problem.n - 1, k=problem.k // 32 * 32)
    rows = problem.m
    depth = 32
    if isinstance(schedule, SimtSchedule) and schedule.parts > 1:
        # Seven uneven planes partition pairs of stages, not equal K ranges.
        if schedule.parts != 7:
            depth = math.lcm(depth, 2 * schedule.tile[2] * schedule.parts)
        # A complete K loop can read A directly and mask the last M tile.
        if problem.k % depth:
            bm = schedule.tile[0]
            rows = math.ceil(rows / bm) * bm
    return replace(problem, m=rows, n=math.ceil(problem.n / 32) * 32, k=math.ceil(problem.k / depth) * depth)
