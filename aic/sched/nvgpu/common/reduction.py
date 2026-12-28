"""CUDA scheduling for reductions and embedding lookup."""

import math
import os
from dataclasses import dataclass

from aic.core.dtypes import float32
from aic.problems.reduction import ReductionOp, ReductionProblem
from aic.sched.nvgpu.target import NvidiaTarget

MAX_REDUCTION_THREADS = 512


def softmax_fits(columns):
    """A fused row keeps at most 64 FP32 values per thread in registers."""
    return 1 <= columns <= MAX_REDUCTION_THREADS * 64


def embedding_warps(tokens):
    """One warp per token. Small batches benefit from more independent blocks."""
    return 1 if tokens <= 512 else 4


@dataclass(frozen=True)
class ReductionSchedule:
    width: int
    threads: int
    splits: int = 1


def reduction_schedule(problem: ReductionProblem, width: int, target: NvidiaTarget = NvidiaTarget("sm_100a"),
                       *, allow_split=False) -> ReductionSchedule:
    """Use the common legal vector width supplied by operand layout analysis."""
    chunks = problem.columns // width
    if problem.column_reduction:
        blocks = math.ceil(chunks / 32) * math.prod(problem.shape[:-2])
        ctas = 4 if target.is_sm100 else 6
        # Large dense maxima need more parallel groups, but the next wave
        # beyond 14 groups of 64 CTAs was slower on both compilation targets.
        budget = ctas * target.profile.sms
        if problem.operation is ReductionOp.MAXIMUM and problem.shape[-2] >= 8192 and chunks >= 256:
            budget = 14 * 64
        splits = max(1, min(math.ceil(budget / blocks), problem.shape[-2] // 64))
        # A warp then owns 32 consecutive scalars. Expose two column
        # blocks instead of serializing four columns in each thread.
        if (problem.operation is ReductionOp.SUM and problem.columns == 64
                and problem.shape[-2] >= 262144 and len(problem.shape) == 2):
            width, splits = 1, 512
        if math.prod(problem.shape) <= 32768 and problem.shape[-2] <= 512:
            splits = 1  # Fold the fill into the only writer on short columns.
        return ReductionSchedule(width, 256, int(os.getenv("AIC_COL_SPLIT", splits)))

    threads = 32
    while threads < chunks and threads < MAX_REDUCTION_THREADS:
        threads *= 2
    if problem.operation is ReductionOp.SOFTMAX:
        if problem.columns <= 128:
            threads = 32
        elif 512 <= problem.columns <= 2048:
            threads = 128
        elif 2048 < problem.columns <= 4096 and width == 4:
            threads = 256
    elif not problem.normalize:
        # Keep multiple loads in flight per lane, including odd scalar rows.
        if 512 <= problem.columns <= 2048:
            threads = 64 if problem.columns <= 1024 else 128
        elif 2048 < problem.columns <= 8192:
            threads = 256
        rows = math.prod(problem.shape[:-1])
        if rows <= 32 and chunks <= 128:
            threads = 32
        elif rows <= 32 and chunks == 256:
            threads = 256
        if allow_split and problem.operation is ReductionOp.SUM and rows <= 128 and chunks >= 32768:
            # Equal partitions permit a branch-free register fold in every CTA.
            parts = 1
            while parts < 256 and chunks % (2 * parts * 512) == 0 and chunks // parts > 16384:
                parts *= 2
            if parts > 1:
                return ReductionSchedule(width, 512, parts)
    if problem.normalize:
        # On large FP32 batches, eight independent scalar loads per lane
        # keep the normalization inputs in registers without a vector alignment requirement.
        if (problem.columns == 1024 and math.prod(problem.shape[:-1]) >= 4096
                and problem.input_types == (float32,) and "AIC_ROW_CHUNKS" not in os.environ):
            return ReductionSchedule(1, 128)
        unroll = int(os.getenv("AIC_ROW_CHUNKS", "2"))
        if unroll > 1 and chunks % (32 * unroll) == 0 and 64 <= chunks // unroll <= MAX_REDUCTION_THREADS:
            threads = chunks // unroll
    return ReductionSchedule(width, threads)


def reduction_schedules(problem, width, target, *, allow_split=False):
    """Preferred schedule first. Never silently replace a requested column split."""
    preferred = reduction_schedule(problem, width, target, allow_split=allow_split)
    yield preferred
    if problem.column_reduction and "AIC_COL_SPLIT" in os.environ:
        return
    # Keep a legal vector layout when a split grid or register budget fails.
    threads = 256 if problem.column_reduction else MAX_REDUCTION_THREADS
    fallback = ReductionSchedule(width, threads)
    if fallback != preferred:
        yield fallback
    scalar = ReductionSchedule(1, threads)
    if scalar not in (preferred, fallback):
        yield scalar
