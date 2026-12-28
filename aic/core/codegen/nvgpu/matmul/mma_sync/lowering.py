"""Resolve the TF32 schedule, physical layout and compiler options before emission."""

from dataclasses import replace

from aic.core.codegen.nvgpu.common.constraints import require_flags, require_integers
from aic.core.codegen.nvgpu.matmul.geometry import CudaGeometry
from aic.core.errors import PolyUnsupported
from aic.sched.matmul import Pipeline, WorkDistribution
from aic.sched.nvgpu.common.schedule import MmaSyncSchedule
from aic.sched.nvgpu.common.tiling import CudaTiling
from aic.sched.nvgpu.target import B200

from ..common.split_k import partition_problem
from ..lowering import checked_tile, validate_resources
from .plan import TF32_MMA, MmaOptions, MmaPipeline, MmaSmemLayout, MmaSyncPlan


def lower(problem, schedule, *, target=None, batch=None):
    profile = target.profile if target is not None else B200
    if not isinstance(schedule, MmaSyncSchedule):
        raise PolyUnsupported("mma.sync requires an mma.sync schedule")
    require_flags(schedule.fold_zero)
    problem = partition_problem(problem, schedule.parts)
    return lower_tile(problem, schedule.tile, schedule.options, schedule=schedule, profile=profile, batch=batch)


def lower_tile(problem, cfg, opts=None, *, swap_ab=False, schedule=None, profile=B200, batch=None):
    """Decode (BM, BN, BK, warps_m, warps_n) into an explicit warp tile."""
    if swap_ab:
        raise PolyUnsupported("mma.sync requires its native operand order")
    if schedule is not None and (cfg != schedule.tile or opts != schedule.options):
        raise PolyUnsupported("MMA tile and options must match the selected schedule")
    opts = dict(opts or {})
    bm, bn, bk, wm, wn = checked_tile(cfg)
    if bm % wm or bn % wn:
        raise PolyUnsupported("invalid MMA warp partition")
    explicit_stages = "stages" in opts
    tiling = CudaTiling((bm, bn, bk), warp=(bm // wm, bn // wn), k_slices=opts.pop("k_slices", 1))
    pipeline = MmaPipeline(
        stages=opts.pop("stages", 2),
        multistage=opts.pop("multistage", False),
        mbarrier=opts.pop("mbar", False),
        fragment_prefetch=opts.pop("frag_pipe", False),
        barrier_group=opts.pop("bar_group", None),
    )
    distribution = WorkDistribution(
        split_k=opts.pop("splitk", 1),
        group_m=opts.pop("group_m", 8),
        persistent=opts.pop("persistent", False),
    )
    logical = CudaGeometry(problem, tiling, pipeline=pipeline, distribution=distribution)
    return _bind_geometry(logical, opts, schedule, profile, batch, explicit_stages=explicit_stages)


def lower_geometry(plan, *, opts=None, profile=B200, batch=None):
    """Geometry owns tiling, pipeline and distribution. Only physical options remain."""
    return _bind_geometry(plan, opts or {}, None, profile, batch, explicit_stages=True)


def _bind_geometry(plan, opts, schedule, profile, batch, *, explicit_stages):
    """Both entry points validate the same resolved geometry and physical options."""
    require_integers(opts.get("pad_a", 0), opts.get("pad_b", 0))
    flags = ("allow_vector_store", "ldmatrix", "swizzle", "asmcp", "rna", "rtstride", "uroff", "distributed_store",
             "debug_clock", "debug_no_zfill", "debug_no_copy")
    known = {"pad_a", "pad_b", "round_at", "rna_mode", "map2", *flags}
    unknown = opts.keys() - known
    if unknown:
        raise PolyUnsupported(f"unknown MMA options: {unknown!r}")
    require_flags(*(opts[key] for key in flags if key in opts))
    tile = plan.tiling
    bm, bn, bk = tile.block
    if tile.warp is None:
        raise PolyUnsupported("provide an MMA warp tile for this block shape")
    pipeline = plan.pipeline
    if type(pipeline) not in (Pipeline, MmaPipeline):
        raise PolyUnsupported("unexpected pipeline family for mma_sync")
    if type(pipeline) is Pipeline:
        pipeline = MmaPipeline(stages=pipeline.stages, multistage=pipeline.stages >= 3)
    m, n, k = plan.compute_shape
    split = plan.distribution.split_k
    if split > 1 and batch is None:
        raise PolyUnsupported("split-K requires a batched contraction")
    if split > 1 and k % (split * bk):
        raise PolyUnsupported("split-K must divide K into whole BK tiles")
    k //= split
    staged = pipeline.stages >= 2 and k % 4 == 0 and n % 4 == 0
    if explicit_stages and pipeline.stages >= 2 and not staged:
        raise PolyUnsupported("explicit MMA staging requires aligned N and K")
    ms = staged and pipeline.stages >= 3 and pipeline.multistage
    if (pipeline.multistage or pipeline.mbarrier) and not ms:
        raise PolyUnsupported("multistage MMA and mbarrier require an active multistage pipeline")
    if pipeline.barrier_group is not None:
        require_integers(pipeline.barrier_group)
        groups = bk // TF32_MMA.shape[2] // tile.k_slices
        if not ms or pipeline.mbarrier or not 0 <= pipeline.barrier_group < groups:
            raise PolyUnsupported("barrier group must select an active multistage MMA step")
    ragged = bool(m % bm or n % bn or k % bk)

    ldm = opts.get("ldmatrix", True)
    # Explicit padding selects the padded layout unless the schedule also specifies swizzling.
    padded = "pad_a" in opts or "pad_b" in opts
    want_swizzle = opts.get("swizzle", not padded)
    swizzle = staged and ldm and want_swizzle
    if swizzle:
        if bk not in (16, 32, 64) or bn % 32:
            raise PolyUnsupported("swizzle needs BK in 16/32/64 and BN multiple of 32")
        if opts.get("pad_a", 0) or opts.get("pad_b", 0):
            raise PolyUnsupported("swizzled MMA storage cannot also use padding")
        pad_a, pad_b = 0, 0
    elif opts.get("swizzle"):
        raise PolyUnsupported("MMA swizzle requires staged ldmatrix loads")
    else:
        pad_a, pad_b = opts.get("pad_a", 4), opts.get("pad_b", 8)
    if min(pad_a, pad_b) < 0:
        raise PolyUnsupported("negative shared memory padding")
    smem = MmaSmemLayout(bk + pad_a, bn + pad_b, swizzle, ldm)
    wm, wn = tile.partitions(tile.warp)
    nt = 32 * wm * wn * tile.k_slices
    if tile.k_slices > 1:
        if batch is not None:
            raise PolyUnsupported("sliced K requires an unbatched product")
        if not (ms and swizzle) or ragged or pipeline.mbarrier or split > 1:
            raise PolyUnsupported("sliced K requires complete swizzled multistage MMA tiles")
        if bk % (tile.k_slices * TF32_MMA.shape[2]):
            raise PolyUnsupported("K slices require whole MMA groups")
    if bk % TF32_MMA.shape[2] or bn % TF32_MMA.shape[1] or (bm * bk) % nt or (bk * bn) % nt or nt > 1024:
        raise PolyUnsupported("invalid tensor-core tile or thread count")
    asmcp = opts.get("asmcp", False)
    rna = opts.get("rna", True)
    round_at = opts.get("round_at", "use" if ms and rna else "load")
    default_mode = ("cutlass" if ms else "int") if staged and rna else "cvt"
    rna_mode = opts.get("rna_mode", default_mode)
    map2 = opts.get("map2", "0")
    if type(map2) in (int, bool) and map2 in (0, 1):
        map2 = str(int(map2))
    options = MmaOptions(
        staged=staged, ragged=ragged, allow_vector_store=opts.get("allow_vector_store", True),
        round_at=round_at,
        rna_mode=rna_mode,
        rna=rna,
        asmcp=asmcp,
        runtime_strides=opts.get("rtstride", asmcp),
        uniform_offsets=opts.get("uroff", False),
        map2=map2,
        distributed_store=opts.get("distributed_store", False),
        debug_clock=opts.get("debug_clock", False),
        debug_no_zfill=opts.get("debug_no_zfill", False),
        debug_no_copy=opts.get("debug_no_copy", False),
    )
    geometry = replace(plan, tiling=tile, pipeline=pipeline, mma=plan.mma or TF32_MMA)
    bound = MmaSyncPlan(geometry, schedule, smem_layout=smem, options=options, batch=batch)
    return validate_resources(bound, profile, batch)
