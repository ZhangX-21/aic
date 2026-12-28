"""Physical SIMT register tiles, shared strides and pipeline invariants."""

from collections.abc import Callable
from dataclasses import dataclass

from aic.core.codegen.nvgpu.common.constraints import require_flags, require_integers
from aic.core.errors import PolyUnsupported
from aic.sched.matmul import Pipeline
from aic.sched.nvgpu.common.schedule import SimtSchedule

from ..geometry import CudaGeometry


@dataclass(frozen=True)
class SimtPipeline(Pipeline):
    async_copy: bool = False
    odd_row_xor: int = 0
    wrap_prefetch: bool = False
    vector_load: bool = False
    async_b: bool = False
    fragment_prefetch: bool = False

    def __post_init__(self):
        super().__post_init__()
        require_integers(self.odd_row_xor)
        require_flags(self.async_copy, self.wrap_prefetch, self.vector_load, self.async_b, self.fragment_prefetch)
        if self.wrap_prefetch and (self.stages != 2 or self.async_copy):
            raise PolyUnsupported("wrapped prefetch requires register double buffering")
        if self.vector_load and not self.wrap_prefetch:
            raise PolyUnsupported("SIMT vector loads require wrapped prefetch")
        if self.async_b and not self.vector_load:
            raise PolyUnsupported("asynchronous B staging requires double-buffered vector prefetch")
        if self.stages not in (1, 2) or (self.async_copy and self.stages != 2):
            raise PolyUnsupported("SIMT supports one stage or double buffering with optional asynchronous copies")


@dataclass(frozen=True)
class SimtSmemLayout:
    """A is stored transposed in shared memory. B can permute groups of four columns."""

    pad_a: int = 0
    permute_b: bool = False

    def strides(self, block):
        bm, bn, _ = block
        return bm + self.pad_a, bn


@dataclass(frozen=True)
class SimtPlan:
    """SIMT owns a rectangular, row-major register tile per thread."""

    geometry: CudaGeometry
    schedule: SimtSchedule | None
    smem_layout: SimtSmemLayout = SimtSmemLayout()
    update_row_pairs: Callable | None = None
    final_single: bool = False

    @property
    def problem(self):
        return self.geometry.problem

    @property
    def column_group(self):
        return self.schedule.column_group if self.schedule and self.schedule.stages is not None else None

    @property
    def fma_group(self):
        return self.schedule.fma_group if self.schedule and self.schedule.stages is not None else None

    def __post_init__(self):
        geometry = self.geometry
        tile = geometry.tiling
        geometry.require_dense_f32()
        if geometry.mma is not None or geometry.distribution.split_k != 1:
            raise PolyUnsupported("SIMT expects direct scheduling without MMA instructions")
        if tile.thread is None or tile.warp is not None:
            raise PolyUnsupported("SIMT requires a thread tile")
        ty, tx = tile.partitions(tile.thread)
        bm, bn, bk = tile.block
        if self.schedule and (self.schedule.parts == 7 or self.schedule.peel_tail) and not geometry.pipeline.vector_load:
            raise PolyUnsupported("uneven or peeled partitions require vector loads with wrapped prefetch")
        if self.schedule and self.schedule.stage_a_ahead:
            if (not geometry.pipeline.async_b or geometry.pipeline.fragment_prefetch or tile.k_slices != 1
                    or not 1 <= self.schedule.stage_a_ahead <= bk):
                raise PolyUnsupported("early A staging requires an independent asynchronous B copy")
        if geometry.pipeline.fragment_prefetch and not (
                geometry.pipeline.async_b and self.update_row_pairs and bk >= 4 and tile.k_slices == 1):
            raise PolyUnsupported("fragment prefetch needs paired FMA and double-buffered async B copies")
        if geometry.block_counts[0] % geometry.distribution.group_m:
            raise PolyUnsupported("SIMT rasterization requires whole groups of CTA rows")
        rm, rn = tile.thread
        mask = geometry.pipeline.odd_row_xor
        if self.update_row_pairs and (rm % 2 or mask or self.fma_group is not None):
            raise PolyUnsupported("paired FMA requires complete row pairs without scalar instruction reordering")
        if mask < 0 or rn % (1 << mask.bit_length()):
            raise PolyUnsupported("odd-row XOR must permute columns within the register tile")
        if self.column_group is not None and (self.column_group <= 0 or rn % self.column_group
                                              or geometry.layout.swap_ab or self.smem_layout.permute_b):
            raise PolyUnsupported("interleaved columns require complete column groups and row-major B")
        if self.fma_group is not None and (self.fma_group <= 0 or rm % self.fma_group or rn % self.fma_group):
            raise PolyUnsupported("FMA group must divide both register tile dimensions")
        slices = tile.k_slices
        nt = tx * ty * slices
        if geometry.pipeline.vector_load:
            m, n, k = geometry.compute_shape
            if (geometry.layout.swap_ab or self.smem_layout.permute_b or k <= 0 or k % bk
                    or bk % 4 or bn % 4 or bm * bk % (4 * nt) or bk * bn % (4 * nt)):
                raise PolyUnsupported("SIMT vector loads require complete aligned vectors in native order")
            if (m % bm or n % bn) and not (self.update_row_pairs and self.column_group == 4
                                           and m > 0 and n >= 4 and n % 4 == 0):
                raise PolyUnsupported("SIMT vector tails require a paired four-column schedule")
        if slices > 1:
            sa, sb = self.smem_layout.strides(tile.block)
            words = geometry.pipeline.stages * bk * (sa + sb) + slices * bm * bn
            if words * 4 > 48 * 1024:
                raise PolyUnsupported("SIMT K slices exceed static shared memory")
        if (bm * bk) % nt or (bk * bn) % nt or nt > 1024:
            raise PolyUnsupported("tile config does not divide thread count")
        if self.smem_layout.pad_a < 0 or (self.smem_layout.permute_b and tile.thread[1] % 4):
            raise PolyUnsupported("invalid SIMT shared-memory layout")
        if geometry.pipeline.stages == 2 and not self.final_single and self.problem.k % (2 * bk):
            raise PolyUnsupported("SIMT double buffering requires pairs of complete K tiles")

    def column_offset(self, j):
        """Adjacent threads own adjacent groups, then advance by one group per thread."""
        if self.column_group is None:
            return j
        width = self.column_group
        tx = self.geometry.tiling.block[1] // self.geometry.tiling.thread[1]
        return (j // width) * tx * width + j % width

    @property
    def load_widths(self):
        bm, bn, bk = self.geometry.tiling.block
        return (bm, bk) if self.geometry.layout.swap_ab else (bk, bn)

    @property
    def output_tile(self):
        return self.geometry.layout.orient(*self.geometry.tiling.thread)

    def output_groups(self, width):
        """Map contiguous logical stores to row-major accumulator slots in compute order."""
        rows, cols = self.output_tile
        if width <= 0 or (self.column_group or cols) % width:
            raise PolyUnsupported("output vector must divide the worker's contiguous columns")
        stride = self.geometry.tiling.thread[1]
        step = stride if self.geometry.layout.swap_ab else 1
        for row in range(rows):
            for col in range(0, cols, width):
                i, j = self.geometry.layout.orient(row, col)
                start = i * stride + j
                yield (row, col), range(start, start + step * width, step)
