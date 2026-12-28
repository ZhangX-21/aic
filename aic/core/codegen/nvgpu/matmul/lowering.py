"""Bind a selected schedule to its instruction family."""

from dataclasses import dataclass
from typing import Protocol

from aic.core.codegen.nvgpu.common.constraints import checked_grid, require_flags
from aic.problems.matmul import MatmulProblem
from aic.core.errors import PolyUnsupported
from aic.sched.nvgpu.target import B200
from aic.sched.nvgpu.common.schedule import MatmulSchedule, MmaSyncSchedule, SimtSchedule, Tcgen05Schedule


class BackendPlan(Protocol):
    """Common view of plans returned by lower_schedule."""

    @property
    def problem(self) -> MatmulProblem: ...

    @property
    def schedule(self) -> MatmulSchedule | None: ...


def select_backend(schedule: MatmulSchedule):
    if isinstance(schedule, SimtSchedule):
        from . import simt

        return simt
    if isinstance(schedule, MmaSyncSchedule):
        from . import mma_sync

        return mma_sync
    if isinstance(schedule, Tcgen05Schedule):
        from . import tcgen05

        return tcgen05
    raise PolyUnsupported("unknown CUDA matmul schedule")


def lower_schedule(problem: MatmulProblem, schedule: MatmulSchedule, *, target=None, batch=None):
    backend = select_backend(schedule)
    if batch is not None and (type(batch) is not int or batch <= 0 or not isinstance(schedule, MmaSyncSchedule)):
        raise PolyUnsupported("batched matmul requires a positive batch and mma.sync")
    if isinstance(schedule, Tcgen05Schedule):
        if target is not None and not target.supports_tcgen05:
            raise PolyUnsupported("tcgen05 requires an architecture-specific SM100 target")
        return backend, backend.lower(problem, schedule)
    return backend, backend.lower(problem, schedule, target=target, batch=batch)


def validate_workspace_parts(parts):
    """The tree reduction accepts powers of two and a dedicated seven-plane case."""
    if type(parts) is not int or parts < 1 or (parts != 7 and parts & (parts - 1)):
        raise PolyUnsupported("unsupported split-K workspace partition count")


def checked_matrix_shape(shape):
    """Snapshot matrix extents before computing workspace strides and grids."""
    if (not isinstance(shape, (tuple, list)) or len(shape) != 2
            or any(type(n) is not int or n <= 0 for n in shape)):
        raise PolyUnsupported("matrix shape requires two positive integers")
    return tuple(shape)


@dataclass(frozen=True)
class SplitReductionPlan:
    shape: tuple[int, int]
    output_shape: tuple[int, int]
    parts: int
    width: int
    grid: tuple[int, int, int]
    threads: int


def plan_split_reduction(shape, parts, output_shape, *, epilogue=None, vector_reduce=False):
    """Prove coverage of the final tree sum before generating either kernel."""
    validate_workspace_parts(parts)
    require_flags(vector_reduce)
    rows, stride = checked_matrix_shape(shape)
    m, n = checked_matrix_shape(output_shape)
    if parts < 2 or m > rows or n > stride:
        raise PolyUnsupported("invalid split-K reduction geometry")
    width = 1 if parts >= 8 or n % 2 else 2
    if (parts == 7 or vector_reduce) and n % 4 == stride % 4 == 0:
        width = 4
    if epilogue is not None:
        width = epilogue.width(width)
    if vector_reduce and width != 4:
        raise PolyUnsupported("SIMT vector reduction requires four aligned outputs per lane")
    if type(width) is not int or width not in (1, 2, 4) or n % width or stride % width:
        raise PolyUnsupported("invalid split-K reduction geometry")
    threads = 256
    grid = checked_grid(-(-m * n // (width * threads)))
    return SplitReductionPlan((rows, stride), (m, n), parts, width, grid, threads)


def checked_tile(cfg):
    """Check the raw scheduler tuple before padding or deriving warp dimensions."""
    if not isinstance(cfg, (tuple, list)) or len(cfg) != 5 or any(type(x) is not int or x <= 0 for x in cfg):
        raise PolyUnsupported("matmul tile requires five positive integers")
    return tuple(cfg)


def smem_bytes(plan):
    """Size explicit FMA and TF32 tiles using the resolved physical strides."""
    geometry = plan.geometry
    bm, bn, bk = geometry.tiling.block
    stages = geometry.pipeline.stages
    slices = geometry.tiling.k_slices
    scratch = 4 * slices * bm * bn if slices > 1 else 0
    layout = plan.smem_layout
    if geometry.tiling.thread is not None:
        return 4 * stages * bk * sum(layout.strides((bm, bn, bk))) + scratch
    # Synchronous tails use one static tile. Staged MMA reuses the ring for K reduction.
    if not plan.options.staged:
        stages = 1
    barriers = 16 * stages if geometry.pipeline.mbarrier and geometry.pipeline.multistage and stages >= 3 else 0
    return max(scratch, 4 * stages * (bm * layout.stride_a + bk * layout.stride_b) + barriers)


def blocks_per_sm(plan, profile):
    """Estimate MMA occupancy from shared storage and measured register overhead."""
    tile = plan.geometry.tiling
    tm, tn = tile.warp
    wm, wn = tile.partitions(tile.warp)
    threads = 32 * wm * wn * tile.k_slices
    regs = 105 + tm * tn // 32
    return min(profile.shared_per_sm // (smem_bytes(plan) + 1024),
               profile.registers_per_sm // (regs * threads), profile.threads_per_sm // threads)


def validate_resources(plan, profile=B200, batch=None):
    """Apply hard limits to SIMT and MMA. Offline plans use the largest supported profile."""
    geometry = plan.geometry
    tile = geometry.tiling
    x, y = tile.partitions(tile.warp or tile.thread)
    threads = x * y * tile.k_slices * (32 if tile.warp else 1)
    if threads > profile.threads_per_block:
        raise PolyUnsupported("sched: too many threads")
    gx, gy, gz = geometry.grid
    parts = plan.schedule.parts if plan.schedule is not None else 1
    checked_grid(gx, gy, gz * parts * (1 if batch is None else batch))
    staged = tile.warp is not None and plan.options.staged
    limit = profile.shared_per_block if staged else min(48 * 1024, profile.shared_per_block)
    if smem_bytes(plan) > limit:
        raise PolyUnsupported("sched: shared memory over the per-block limit")
    pipeline = geometry.pipeline
    if staged and pipeline.stages > 9 and not (pipeline.mbarrier and pipeline.multistage):
        raise PolyUnsupported("sched: cp.async wait_group supports at most nine stages")
    return plan


def validate_explicit(plan, profile):
    """Retain the conservative occupancy requirement for explicit schedule IR."""
    validate_resources(plan, profile)
    tile = plan.geometry.tiling
    if tile.warp:
        x, y = tile.partitions(tile.warp)
        if 255 * 32 * x * y * tile.k_slices > profile.registers_per_sm or not blocks_per_sm(plan, profile):
            raise PolyUnsupported("sched: not even one MMA block fits on an SM")
