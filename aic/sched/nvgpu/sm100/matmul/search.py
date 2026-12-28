"""ISL tile footprints and resource-aware ranking for standalone SM100 GEMM."""

import math
from functools import lru_cache

from ....isl_select import _MatmulStmt, analyze
from ....select import MatmulOptions
from ...common.schedule import MmaSyncSchedule, PersistentSchedule, SimtSchedule, SingleCtaSchedule, padded_problem
from ...target import B200
from . import fp32
from .candidates import mma_candidates, standalone_candidates

TOP_K = 4

# B200 relative work units, calibrated with interleaved CUDA graph timings.
# One-wave grids cannot amortize cluster setup across persistent iterations.
_CLUSTER_STARTUP = 1.5e9
_REDUCTION_LAUNCH = 0.6e9
_TMA_OVERLAP = 0.75


@lru_cache(maxsize=1024)
def _stats(m, n, k, bm, bn, bk):
    return analyze(_MatmulStmt(m, n, k), dict(y=0, x=1, k=2, a=0, b=1), bm, bn, bk)


def _cost(problem, schedule, device=B200, *, preferred=False):
    """Dimensionless work estimate. Weights express relative costs, not predicted latency."""
    m, n, k = problem.m, problem.n, problem.k
    copy_bytes = 0
    if isinstance(schedule, (SingleCtaSchedule, SimtSchedule)) and schedule.pad_inputs:
        physical = padded_problem(problem, schedule)
        for src, dst in zip(problem.buffer_shapes[:2], physical.buffer_shapes[:2]):
            if src != dst:
                copy_bytes += 4 * (math.prod(src) + math.prod(dst))
        if schedule.parts == 1 and (m != physical.m or n != physical.n):
            copy_bytes += 4 * (m * n + physical.m * physical.n)
        m, n, k = physical.m, physical.n, physical.k
    parts = schedule.parts
    if isinstance(schedule, SimtSchedule) and schedule.pad_inputs and parts == 7 and k == 1024:
        # Model the longest of the four 160- and three 128-element planes.
        k = 160
    elif isinstance(schedule, SimtSchedule) and parts == 7 and (m, n, k) == (1000, 1000, 1000):
        k = 144
    else:
        if min(m, n, k) <= 0 or k % parts:
            return math.inf
        k //= parts
    pairs = isinstance(schedule, PersistentSchedule)
    single = isinstance(schedule, SingleCtaSchedule)
    if pairs or single:
        bm, bn = (256 if pairs else schedule.block_m), schedule.block_n
        bk = 32 * (schedule.stages if pairs and schedule.full_cycles else 1)
        columns = bn * (2 if pairs else 1)
        shared = ((128 if pairs else bm) + bn // (2 if pairs else 1)) * 128 * schedule.stages + 1280
        if single and schedule.paired_cta:
            shared = (64 + bn) * 128 * schedule.stages + 1280
        if pairs:
            shared += 32768  # Single CTAs reuse input storage for output.
        if columns > device.tmem_columns or shared > device.shared_per_block:
            return math.inf
        workers = schedule.pairs if pairs else device.sms
        rate = 1.0
    else:
        bm, bn, bk, x, y = schedule.tile
        if isinstance(schedule, MmaSyncSchedule):
            threads = 32 * x * y * schedule.options.get("k_slices", 1)
            stages = schedule.options.get("stages", 1)
            # Shorter K tiles reduce masked loads. Aligned reductions benefit from BK=32.
            rate = 0.36 if bk == (16 if k % 32 else 32) else 0.32
            if stages == 1:
                rate = 0.12
        else:
            threads = bm * bn // (x * y) * schedule.k_slices
            stages = schedule.stages or 1
            rate = 0.11 if stages > 1 else 0.055
        shared = 4 * (bm + bn) * bk * stages
        registers = 48 + bm * bn // threads
        if isinstance(schedule, SimtSchedule) and schedule.paired_rows:
            # Include the transposed A padding and live copy/fragment registers.
            # B200 measurements for BK=8 and BK=16 gave ~224 and ~168 registers.
            shared += 4 * schedule.pad_a * bk * stages
            registers = fp32.paired_registers(schedule.tile)
        resident = min(device.threads_per_sm // threads, device.registers_per_sm // (registers * threads),
                       device.shared_per_sm // shared)
        if not resident or threads > device.threads_per_block or shared > device.shared_per_block:
            return math.inf
        # Extra resident CTAs hide latency but share the same execution units.
        workers = device.sms
        rate *= 1 + 0.04 * (min(resident, 3) - 1)

    stats = _stats(m, n, k, bm, bn, bk)
    blocks = stats["blocks"] * parts
    if isinstance(schedule, SimtSchedule):
        # Two-warp CTAs need a second block per SM to cover memory latency.
        active_threads = threads * min(resident, max(1, blocks / workers))
        rate *= min(1, active_threads / 128)
    waves = math.ceil(blocks / workers)
    utilization = blocks / (waves * (device.sms // 2 if pairs else workers))
    traffic = stats["traffic_bytes"] * parts
    if pairs and schedule.multicast_b:
        traffic -= 2 * stats["B"]["loads"]
    compute = stats["padded_flops"] * parts / (rate * utilization)
    reduction = 4 * m * n * (parts + 1) if parts > 1 else 0
    score = compute + 24 * (traffic + reduction) + 80 * copy_bytes

    # Calibrated for one wave with at least one full output tile. Skinny
    # grids can spend most of their time on masked rows or columns.
    if (single or pairs) and waves == 1 and m >= bm and n >= bn and k <= 2048:
        # Overlap only input reads, never output stores, packing or reduction.
        reads = traffic - 4 * stats["C"]["loads"] * parts
        score -= _TMA_OVERLAP * min(compute, 24 * reads)
        if pairs:
            score += _CLUSTER_STARTUP
        if parts > 1:
            score += _REDUCTION_LAUNCH
        return score
    # Retain the measured prior outside the one-wave TMA model.
    return score * (0.8 if preferred else 1)


def _rank(problem, candidates, preferred=None):
    scores = []
    for schedule in candidates:
        if schedule is None or any(s == schedule for _, s in scores):
            continue
        cost = _cost(problem, schedule, preferred=schedule == preferred)
        if math.isfinite(cost):
            scores.append((cost, schedule))
    return tuple(s for _, s in sorted(scores, key=lambda entry: entry[0]))


def ranked_mma(problem):
    return _rank(problem, mma_candidates(problem.n, problem.k))


def ranked_schedules(problem, target, tf32):
    """Only standalone products can use workspace, clipped stores and single-CTA TMA."""
    options = MatmulOptions(tf32=tf32, allow_workspace=True)
    preferred, choices = standalone_candidates(problem, target, options)
    ranked = _rank(problem, choices, preferred)
    if preferred in ranked[TOP_K:]:
        ranked = (*ranked[:TOP_K - 1], preferred, *(s for s in ranked[TOP_K - 1:] if s != preferred))
    return ranked
