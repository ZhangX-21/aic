"""TF32 instruction, shared layout, pipeline and execution plan for mma.sync."""

from dataclasses import dataclass

from aic.core.codegen.nvgpu.common.constraints import require_flags
from aic.core.codegen.nvgpu.matmul.geometry import CudaGeometry
from aic.core.errors import PolyUnsupported
from aic.sched.matmul import Pipeline
from aic.sched.nvgpu.common.schedule import MmaSyncSchedule
from aic.sched.nvgpu.common.tiling import MmaConfig

TF32_MMA = MmaConfig((16, 8, 8))


@dataclass(frozen=True)
class MmaPipeline(Pipeline):
    multistage: bool = False
    mbarrier: bool = False
    fragment_prefetch: bool = False
    barrier_group: int | None = None

    def __post_init__(self):
        require_flags(self.multistage, self.mbarrier, self.fragment_prefetch)
        super().__post_init__()
        if self.multistage and self.fragment_prefetch:
            raise PolyUnsupported("fragment prefetch is controlled by the multistage loop")


@dataclass(frozen=True)
class MmaSmemLayout:
    """Physical strides of A[M,K] and B[K,N] inside a shared-memory stage."""

    stride_a: int
    stride_b: int
    swizzle: bool
    ldmatrix: bool


@dataclass(frozen=True)
class MmaOptions:
    staged: bool
    ragged: bool
    round_at: str
    rna_mode: str
    rna: bool
    asmcp: bool
    runtime_strides: bool
    uniform_offsets: bool
    map2: str
    debug_clock: bool
    debug_no_zfill: bool
    debug_no_copy: bool
    allow_vector_store: bool = True
    distributed_store: bool = False

    def __post_init__(self):
        require_flags(self.staged, self.ragged, self.rna, self.asmcp, self.runtime_strides, self.uniform_offsets,
                      self.debug_clock, self.debug_no_copy, self.debug_no_zfill, self.allow_vector_store,
                      self.distributed_store)
        if self.asmcp and not self.runtime_strides:
            raise PolyUnsupported("inline async copies require runtime strides")
        if self.runtime_strides and self.uniform_offsets:
            raise PolyUnsupported("runtime strides and uniform offsets select different address calculations")
        if self.runtime_strides or self.uniform_offsets:
            if not self.staged or self.ragged or self.map2 == "1":
                raise PolyUnsupported("flat addressing requires standard staged copies of complete tiles with zero fill")
        if not self.staged and not self.rna:
            raise PolyUnsupported("synchronous MMA loads always round to TF32")
        if (not self.staged or not self.rna) and (self.rna_mode != "cvt" or self.round_at != "load"):
            raise PolyUnsupported("custom rounding requires staged MMA with RNA enabled")
        if self.round_at not in ("load", "mid", "use"):
            raise PolyUnsupported("invalid MMA rounding stage")
        if self.rna_mode not in ("int", "cutlass", "imad", "mix", "cvt"):
            raise PolyUnsupported("invalid MMA rounding mode")
        if self.map2 not in ("0", "1", "b"):
            raise PolyUnsupported("invalid MMA copy mapping")


@dataclass(frozen=True)
class MmaSyncPlan:
    geometry: CudaGeometry
    schedule: MmaSyncSchedule | None
    smem_layout: MmaSmemLayout
    options: MmaOptions
    batch: int | None = None

    @property
    def accumulators_per_lane(self):
        """Each warp distributes its MMA output elements across 32 lanes."""
        m, n, _ = self.geometry.mma.shape
        return m * n // 32

    @property
    def problem(self):
        return self.geometry.problem

    def __post_init__(self):
        geometry = self.geometry
        tile = geometry.tiling
        geometry.require_dense_f32()
        if geometry.mma != TF32_MMA:
            raise PolyUnsupported("this backend implements single-CTA TF32 m16n8k8 only")
        if geometry.layout.swap_ab or tile.warp is None or tile.thread is not None:
            raise PolyUnsupported("mma.sync requires its native warp fragment layout")
        wm, wn = tile.partitions(tile.warp)
        tm, tn = tile.warp
        im, inn, ik = geometry.mma.shape
        if tm % im or tn % inn or tile.block[2] % ik:
            raise PolyUnsupported("tensor-core tile config")
        opts = self.options
        parts = self.schedule.parts if self.schedule else 1
        if self.batch is not None and (type(self.batch) is not int or self.batch <= 0 or parts > 1):
            raise PolyUnsupported("batched MMA requires a positive batch without workspace partitions")
        # Flat source pointers lose partition offsets. IMAD and uniform offsets use gridDim.z as one.
        planes = (self.batch or 1) * geometry.distribution.split_k * parts
        if planes > 1 and (opts.runtime_strides or opts.uniform_offsets or opts.rna_mode in ("imad", "mix")):
            raise PolyUnsupported("flat addressing and IMAD rounding require a single grid plane")
        ms = opts.staged and geometry.pipeline.stages >= 3 and geometry.pipeline.multistage
        bm, bn, bk = tile.block
        nt = 32 * wm * wn * tile.k_slices
        depth = self.problem.k // geometry.distribution.split_k
        if ms and not geometry.pipeline.mbarrier and ((depth + bk - 1) // bk) * bk >= 2**31:
            raise PolyUnsupported("multistage MMA loop exceeds signed 32-bit K range")
        if (geometry.pipeline.fragment_prefetch or geometry.pipeline.mbarrier) and bk // ik // tile.k_slices < 2:
            raise PolyUnsupported("fragment prefetch and mbarrier release require at least two MMA steps")
        if opts.staged and (bm * bk % (4 * nt) or bk * bn % (4 * nt)):
            raise PolyUnsupported("staged MMA requires complete 16-byte copies per thread")
        if (opts.staged or self.smem_layout.ldmatrix) and self.smem_layout.stride_a % 4:
            raise PolyUnsupported("MMA A rows must be aligned for vector copies or ldmatrix")
        if opts.staged and self.smem_layout.stride_b % 4:
            raise PolyUnsupported("staged MMA B rows require 16-byte alignment")
        if opts.runtime_strides or opts.uniform_offsets:
            fast_a = nt % (bk // 4) == 0
            fast_b = opts.map2 == "0" and nt % (bn // 4) == 0
            if opts.asmcp:
                if not ms or geometry.pipeline.mbarrier or not (fast_a and fast_b):
                    raise PolyUnsupported("inline async copies require aligned multistage tiles without mbarrier")
                # The inline template sign-extends the byte displacement from each lane's first chunk.
                last_a = (bm - nt // (bk // 4)) * depth * 4
                last_b = (bk - nt // (bn // 4)) * self.problem.n * 4
                if max(last_a, last_b) >= 2**31:
                    raise PolyUnsupported("inline async copy exceeds signed 32-bit byte offset")
            if not (fast_a or fast_b):
                raise PolyUnsupported("flat addressing requires a compatible copy mapping")
        if opts.debug_clock and (not ms or self.problem.m < wm * wn * tile.k_slices or self.problem.n < 4):
            raise PolyUnsupported("debug_clock requires multistage MMA and four output words per warp")
        if opts.debug_no_copy and (not opts.staged or ms):
            raise PolyUnsupported("debug_no_copy requires the ordinary cp.async loop")
        if opts.debug_no_zfill and (not opts.staged or opts.ragged or opts.runtime_strides
                                    or opts.uniform_offsets or opts.map2 != "0"):
            raise PolyUnsupported("debug_no_zfill requires complete tiles and standard asynchronous copies")
        if opts.round_at != "load" and not ms:
            raise PolyUnsupported("late MMA rounding requires multistage execution")
        if opts.map2 != "0":
            # Two 16-byte chunks per lane for A and eight lanes per B row.
            lanes_a, lanes_b = bk // 8, 8
            paired_a = opts.map2 == "1"
            if (not opts.staged or opts.ragged or opts.asmcp
                    or (paired_a and (nt % lanes_a or bm % (nt // lanes_a)))
                    or nt % lanes_b or bk % (nt // lanes_b) or bn % (4 * lanes_b)):
                raise PolyUnsupported("paired MMA copies require complete aligned staged tiles")
        if opts.distributed_store and (
                not opts.allow_vector_store or tile.k_slices != 4 or wm * wn != 1 or tn % (2 * inn)):
            raise PolyUnsupported("distributed MMA stores require vector stores and four single-warp slices")
