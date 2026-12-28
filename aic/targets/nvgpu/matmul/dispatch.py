"""Select a standalone or graph GEMM and run optional target-side tuning."""

import os
from functools import partial

from aic.core.codegen.nvgpu.matmul.compiler import emit_program
from aic.core.codegen.nvgpu.matmul.contraction import contraction_problem, emit_contraction
from aic.core.codegen.nvgpu.matmul.lowering import lower_schedule, validate_explicit
from aic.core.errors import PolyUnsupported
from aic.sched.lower import active_plan
from aic.sched.nvgpu.common.schedule import MmaSyncSchedule, Tcgen05Schedule
from aic.sched.nvgpu.select import use_standalone_search
from aic.sched.nvgpu.target import NvidiaTarget
from aic.sched.select import MatmulOptions, matmul_schedules
from aic.sched.strategy import TilingMode, manual_override, tiling_mode


def _time_tiles(chip, *args):
    from aic.targets.nvgpu.matmul.tune import tune_matmul

    return tune_matmul(*args, chip=chip)


def standalone_program(problem, target, *, tf32):
    """Direct compilation owns temporary storage and supports persistent SM100 TF32."""
    options = MatmulOptions(tf32=tf32, allow_workspace=True)
    search = use_standalone_search(problem, target, options)
    if tf32 and tiling_mode() != TilingMode.DEFAULT and not search:
        return None
    for schedule in matmul_schedules(problem, target, options, tune=partial(_time_tiles, target.chip)):
        if tf32 and not search and schedule.parts == 1 and not isinstance(schedule, Tcgen05Schedule):
            return None
        try:
            return emit_program(problem, schedule, target=target)
        except PolyUnsupported:
            if not search:
                raise
    return None


def compile_contraction(st, idx, match, chip, zero_init, epilogue=None):
    """Emit the first legal schedule. Only retire a fill if the kernel absorbs it."""
    problem = contraction_problem(st, match, epilogue)
    batch = st.bounds[match["batch"]] if "batch" in match else None
    options = MatmulOptions(tf32=os.getenv("AIC_TF32") == "1", zero_init=zero_init,
                            fused=epilogue is not None, batch=batch)

    def emit(schedule, *, explicit=False):
        backend, plan = lower_schedule(problem, schedule, target=NvidiaTarget(chip), batch=batch)
        if explicit:
            validate_explicit(plan, NvidiaTarget(chip).profile)
        fold = zero_init and (options.fused or schedule.fold_zero)
        return emit_contraction(st, idx, match, plan, epilogue, backend.emit, zero_init=fold, batch=batch)

    explicit = active_plan() if batch is None else None
    if explicit is not None:
        return emit(explicit.schedule(problem, tf32=options.tf32), explicit=True)
    if zero_init and batch is None and (options.fused or options.tf32) and tiling_mode() == TilingMode.AUTOTUNE:
        from aic.targets.nvgpu.matmul.tune import tune_contraction

        manual_override("AIC_TC_TILE" if options.tf32 else "AIC_MM_TILE")
        return tune_contraction(st, idx, match, epilogue, chip, options.tf32)
    for schedule in matmul_schedules(problem, NvidiaTarget(chip), options, tune=partial(_time_tiles, chip)):
        try:
            return emit(schedule)
        except PolyUnsupported:
            key = "AIC_TC_TILE" if isinstance(schedule, MmaSyncSchedule) else "AIC_MM_TILE"
            if manual_override(key, required=False):
                raise
    return None
