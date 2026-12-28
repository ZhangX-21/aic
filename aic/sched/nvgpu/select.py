"""CUDA policy dispatch."""

import os

from ..strategy import TilingMode, manual_override, tiling_mode
from .common import candidates
from .common.matmul import matmul_tile
from .common.schedule import MmaSyncSchedule, SimtSchedule
from .common.mma_sync import tensor_core_candidates, tensor_core_tile
from .sm100.matmul import candidates as sm100_candidates, policy as sm100


def specialized_schedule(problem, target, options):
    keys = ("AIC_TC_TILE", "AIC_SELECT", "AIC_TC_STAGES", "AIC_TC_MS") if options.tf32 else ("AIC_MM_TILE", "AIC_MM_OPT")
    if any(os.getenv(key) for key in keys):
        return None
    return sm100_candidates.recommended(problem, target, options)


def _standalone_search(problem, target, options):
    return (target.is_sm100 and options.allow_workspace and options.zero_init and options.batch is None
            and not options.fused and min(problem.m, problem.n, problem.k) > 0)


def use_standalone_search(problem, target, options):
    if not _standalone_search(problem, target, options):
        return False
    mode = tiling_mode()
    if mode != TilingMode.DEFAULT:
        return mode in (TilingMode.ISL, TilingMode.AUTOTUNE)
    if options.tf32:
        return not os.getenv("AIC_SELECT") and not sm100.tensor_core_overridden()
    return not os.getenv("AIC_MM_TILE") and not os.getenv("AIC_MM_OPT")


def matmul_schedules(problem, target, options, *, tune=None):
    shape = problem.m, problem.n, problem.k
    mode = tiling_mode()
    if use_standalone_search(problem, target, options):
        from .sm100.matmul.search import TOP_K, ranked_schedules

        manual_override("AIC_TC_TILE" if options.tf32 else "AIC_MM_TILE")
        ranked = ranked_schedules(problem, target, options.tf32)
        if ranked:
            winner = ranked[0]
            if mode == TilingMode.AUTOTUNE and len(ranked) > 1:
                if tune is None:
                    raise ValueError("autotune requires a timing callback")
                winner = tune(*shape, ranked[:TOP_K], False)
            yield winner
            # If lowering rejects the ISL winner, try the measured template first.
            backup = specialized_schedule(problem, target, options)
            if backup is not None and backup != winner:
                yield backup
            yield from (s for s in ranked if s != winner and s != backup)
            return
    if (mode == TilingMode.ISL and target.is_sm100 and options.tf32 and options.batch is None):
        from .sm100.matmul.search import ranked_mma

        manual_override("AIC_TC_TILE")
        yield from ranked_mma(problem)
        yield SimtSchedule(candidates.DEFAULT_MM_TILE, fold_zero=options.fused)
        return
    if mode == TilingMode.DEFAULT:
        selected = specialized_schedule(problem, target, options)
        if selected:
            yield selected
    if options.tf32:
        yield MmaSyncSchedule(*tensor_core_tile(*shape, target=target, batch=options.batch))
        if options.batch is not None:
            return
    default = (sm100.fallback_tile(problem.m, problem.n) if options.fused and target.is_sm100
               else candidates.DEFAULT_MM_TILE)
    # Plain Poly SIMT reads the output initialized by the preceding fill.
    fold_zero = options.fused or options.allow_workspace
    tile = matmul_tile(*shape, accumulate=not (options.zero_init and fold_zero), default=default, tune=tune)
    yield SimtSchedule(tile, fold_zero=fold_zero)


def matmul_candidates(problem, target, options):
    """Generate timing candidates in stable order, including alternative operand layouts."""
    if _standalone_search(problem, target, options):
        from .sm100.matmul.search import ranked_schedules

        yield from ranked_schedules(problem, target, options.tf32)
        return
    if target.is_sm100:
        yield from sm100_candidates.contraction_candidates(problem, target, options)
    if options.tf32:
        for tile, opts in tensor_core_candidates(problem.n, problem.k):
            yield MmaSyncSchedule(tile, opts)
    else:
        yield from candidates.simt_candidates(swap_ab=True)
