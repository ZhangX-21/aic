"""Resolve SIMT register tiling and staging choices."""

from dataclasses import replace

from aic.core.codegen.nvgpu.common.constraints import require_flags, require_integers
from aic.core.errors import PolyUnsupported
from aic.sched.matmul import MatmulLayout, Pipeline, WorkDistribution
from aic.sched.nvgpu.common.schedule import SimtSchedule
from aic.sched.nvgpu.common.tiling import CudaTiling
from aic.sched.nvgpu.target import B200

from ..common.split_k import partition_problem
from ..lowering import checked_tile, validate_resources
from ..geometry import CudaGeometry
from .plan import SimtPipeline, SimtPlan, SimtSmemLayout


def lower(problem, schedule, *, target=None, batch=None):
    profile = target.profile if target is not None else B200
    if not isinstance(schedule, SimtSchedule):
        raise PolyUnsupported("SIMT requires a SIMT schedule")
    if batch is not None:
        raise PolyUnsupported("SIMT expects an unbatched product")
    require_integers(schedule.parts, schedule.k_slices, schedule.group_m, schedule.pad_a, schedule.stage_a_ahead)
    require_integers(*(v for v in (schedule.column_group, schedule.fma_group) if v is not None))
    require_flags(schedule.swap_ab, schedule.paired_rows, schedule.pad_inputs,
                  schedule.peel_tail, schedule.vector_reduce, schedule.fold_zero)
    final_single = schedule.parts == 7 and not schedule.pad_inputs
    if final_single:
        if ((problem.m, problem.n, problem.k) != (1000, 1000, 1000)
                or schedule.tile != (64, 128, 8, 16, 8) or schedule.stages != 2
                or schedule.k_slices != 1 or not schedule.async_b or not schedule.paired_rows
                or schedule.column_group != 4 or schedule.stage_a_ahead or schedule.fragment_prefetch
                or schedule.peel_tail):
            raise PolyUnsupported("direct seven-plane split requires the 1000-cube paired pipeline")
    elif schedule.parts == 7:
        # This template indexes both inputs in absolute K coordinates.
        wide = schedule.peel_tail and schedule.tile == (64, 128, 8, 16, 8)
        if (problem.k != 1024 or not (wide or schedule.tile == (32, 128, 16, 16, 4))
                or schedule.stages != 2 or schedule.k_slices != 1):
            raise PolyUnsupported("uneven padded split requires a 1024-wide double-buffered product")
    else:
        problem = partition_problem(problem, schedule.parts)
    cfg = checked_tile(schedule.tile)
    if schedule.swap_ab and schedule.parts > 1:
        raise PolyUnsupported("SIMT partial sums require native operand order")
    if schedule.peel_tail and (not schedule.pad_inputs or schedule.parts not in (7, 8)):
        raise PolyUnsupported("peeled SIMT tails require seven or eight padded partitions")
    if schedule.vector_reduce and (schedule.parts == 1 or schedule.peel_tail):
        raise PolyUnsupported("vector reduction requires a split product with a standard reduction")

    stages = schedule.stages
    flags = frozenset()
    if stages is None:
        require_integers(schedule.odd_row_xor)
        require_flags(schedule.wrap_prefetch, schedule.vector_load, schedule.async_b, schedule.fragment_prefetch)
        if (schedule.k_slices != 1 or schedule.odd_row_xor or schedule.wrap_prefetch
                or schedule.vector_load or schedule.async_b or schedule.fragment_prefetch
                or schedule.paired_rows or schedule.stage_a_ahead or schedule.column_group is not None
                or schedule.fma_group is not None):
            raise PolyUnsupported("SIMT register and prefetch options require explicit staging")
        flags = schedule.flags
        if not isinstance(flags, (set, frozenset)) or flags - {"cpasync", "dbuf", "pada", "permb"}:
            raise PolyUnsupported("unsupported SIMT flags")
        double = bool(flags & {"cpasync", "dbuf"})
        stages = 2 if double else 1
    elif type(stages) is not int or stages <= 0:
        raise PolyUnsupported("SIMT requires a positive integer stage count")

    tile = CudaTiling(cfg[:3], thread=cfg[3:], k_slices=schedule.k_slices)
    pipeline = SimtPipeline(
        stages=stages, async_copy=stages == 2 and "cpasync" in flags,
        odd_row_xor=schedule.odd_row_xor, wrap_prefetch=schedule.wrap_prefetch,
        vector_load=schedule.vector_load, async_b=schedule.async_b, fragment_prefetch=schedule.fragment_prefetch,
    )
    geometry = CudaGeometry(problem, tile, MatmulLayout(swap_ab=schedule.swap_ab), pipeline=pipeline,
                            distribution=WorkDistribution(group_m=schedule.group_m))
    pad_a = schedule.pad_a or (4 if "pada" in flags else 0)
    smem = SimtSmemLayout(pad_a=pad_a, permute_b="permb" in flags)
    update = None
    if schedule.paired_rows:
        from ...sm100.f32x2_fma import emit_f32x2_row_fma

        update = emit_f32x2_row_fma
    plan = SimtPlan(geometry, schedule, smem_layout=smem, update_row_pairs=update, final_single=final_single)
    return validate_resources(plan, profile)


def lower_geometry(plan, *, profile=B200):
    """Bind a preselected geometry without a second source of schedule options."""
    if type(plan.pipeline) not in (Pipeline, SimtPipeline):
        raise PolyUnsupported("unexpected pipeline family for simt")
    if type(plan.pipeline) is Pipeline:
        plan = replace(plan, pipeline=SimtPipeline(plan.pipeline.stages))
    return validate_resources(SimtPlan(plan, None), profile)
