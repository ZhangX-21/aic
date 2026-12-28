"""Validate SM100 TMA geometry before emitting single-CTA or persistent GEMM."""

from aic.core.codegen.nvgpu.common.constraints import checked_grid, require_flags
from aic.core.codegen.nvgpu.sm100.tcgen05_gemm_ops import SWIZZLED_TILE_ALIGNMENT
from aic.core.dtypes import float32
from aic.core.errors import PolyUnsupported
from aic.sched.nvgpu.common.schedule import SingleCtaSchedule, Tcgen05Schedule
from aic.sched.nvgpu.sm100.matmul.single_cta import MAX_K, supports_pipeline
from aic.sched.nvgpu.target import B200

from ..lowering import validate_workspace_parts
from .storage import persistent_layout
from .plan import SingleStorage, Tcgen05Plan


def lower(problem, schedule):
    if not isinstance(schedule, Tcgen05Schedule):
        raise PolyUnsupported("SM100 tcgen05 requires a single-CTA or persistent TF32 schedule")
    require_flags(schedule.fold_zero)
    validate_workspace_parts(schedule.parts)
    p = problem
    bn = schedule.block_n
    if any(type(n) is not int or n < 1 for n in (p.m, p.n, p.k, bn, schedule.stages, schedule.parts)):
        raise PolyUnsupported("TF32 requires positive integer dimensions, stages and partitions")
    if (p.n < 32 or p.n % 4 or p.k % 4 or bn not in (64, 128, 192, 256)
            or any(t != float32 for t in (p.dtype_a, p.dtype_b, p.dtype_acc, p.dtype_out))):
        raise PolyUnsupported("TF32 TMA requires aligned dense float32 matrices")
    if isinstance(schedule, SingleCtaSchedule):
        require_flags(schedule.pad_inputs)
        if (any(type(v) is not int for v in (schedule.block_m, schedule.k_group, schedule.leading_empty_stages,
                                              schedule.producer_warp))
                or type(schedule.paired_cta) is not bool or type(schedule.elect_lane) is not bool):
            raise PolyUnsupported("invalid TF32 single-CTA configuration")
        if schedule.leading_empty_stages and (p.m, p.n, p.k) != (1024, 1024, 2048):
            raise PolyUnsupported("short first TMA group requires the validated long-K geometry")
        if schedule.block_m == 64 and (p.m != 64 or p.n != 4096 or p.k not in (1024, 2048)):
            raise PolyUnsupported("64-row TF32 requires the validated standalone split geometry")
        if schedule.paired_cta:
            shape = (1024, 1024, 2048) if schedule.elect_lane else (1000, 1000, 1000)
            if (p.m, p.n, p.k) != shape:
                raise PolyUnsupported("paired TF32 requires the validated pipeline geometry")
        if not supports_pipeline(schedule) or not 0 < p.k <= MAX_K:
            raise PolyUnsupported("unsupported single-CTA TF32 pipeline")
        # TMA sees the full K extent. Never zero-pad across partition boundaries.
        if schedule.parts > 1 and p.k % (32 * schedule.k_group * schedule.parts):
            raise PolyUnsupported("TF32 partitions require complete TMA groups")
        count = 2 if schedule.paired_cta else 1
        bm = schedule.block_m
        grid = checked_grid(count * -(-p.n // (bn * count)), -(-p.m // bm), schedule.parts)
        a_bytes = bm * 128 // count
        stage_bytes = a_bytes + bn * 128
        slots = schedule.stages // schedule.k_group
        scratch = schedule.stages * stage_bytes
        smem = scratch + SWIZZLED_TILE_ALIGNMENT + (2 * slots + 2) * 8
        if smem > B200.shared_per_block:
            raise PolyUnsupported("TF32 pipeline exceeds SM100 shared memory")
        return Tcgen05Plan(p, schedule, SingleStorage(a_bytes, stage_bytes, slots, scratch, smem), grid)
    require_flags(schedule.full_cycles, schedule.fast_wait)
    if type(schedule.group_m) is not int or type(schedule.multicast_b) is not bool:
        raise PolyUnsupported("invalid persistent TF32 configuration")
    if schedule.group_m not in (1, 4, 8, 16) or (schedule.multicast_b and schedule.group_m == 1):
        raise PolyUnsupported("unsupported persistent TF32 row group for this multicast mode")
    elif p.m % 256 or p.n % 32 or p.k % 32 or schedule.parts != 1:
        raise PolyUnsupported("persistent TF32 requires complete M and K tiles")
    storage, waves = persistent_layout(p.m, p.n, p.k, bn, schedule.stages, schedule.pairs,
                                       tf32=True, multicast=schedule.multicast_b)
    return Tcgen05Plan(p, schedule, storage, checked_grid(2 * waves.pairs), waves)
