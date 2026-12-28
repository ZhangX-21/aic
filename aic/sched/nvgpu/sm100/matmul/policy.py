"""Measured SM100 schedules for standalone and fused FP32/TF32 GEMM."""

import math
import os
from dataclasses import replace

from aic.sched.strategy import vectorization_enabled

from ...common.candidates import DEFAULT_MM_TILE, SMALL_MM_TILE
from ...common.schedule import MmaSyncSchedule, PersistentSchedule, SimtSchedule
from ...target import B200
from . import single_cta
from .fp32 import direct_fp32, select_fp32, split_fp32
from .persistent import balanced_count, pair_count

# On the measured GPU, 37 four-CTA clusters needed a second dispatch wave.
MAX_MULTICAST_CLUSTERS = 36


def multicast_schedule(problem, schedule):
    """Pair adjacent M tiles so both MMA groups use the same B and advance together."""
    if schedule.block_n != 256 or min(problem.m, problem.n) <= 0 or problem.m % 512 or problem.n % 256:
        return None
    clusters = (problem.m // 512) * (problem.n // 256)
    active = balanced_count(clusters, MAX_MULTICAST_CLUSTERS)
    return replace(schedule, multicast_b=True, pairs=2 * active)


def _direct_tf32(m, n, k):
    """Choose the N width before counting persistent CTA pairs. TMA clips the last store."""
    capacity = B200.sms // 2
    rows = m // 256
    blocks = k // 32
    if n % 32 or k % 4:
        return None
    # Four independent K partitions fill up to 128 SMs and use at most 4 MiB.
    if (min(m, n) == 64 and 3584 <= max(m, n) <= 4096 and max(m, n) % 128 == 0
            and k == 2048 and os.getenv("AIC_MM_SLICED_K", "1") == "1"):
        return replace(single_cta.NARROW, parts=4) if n == 64 else single_cta.DEEP_SPLIT
    if single_cta.fits_medium_grid(m, n, k):
        # Amortize barrier traffic on long reductions with full TMA transfers.
        return single_cta.LONG_K if single_cta.use_long_k(n, k) else single_cta.NARROW
    if m % 256 or k % 32:
        return None
    if min(m, n) < 2048 or k < 256:
        return None
    tiles = rows * math.ceil(n / 256)
    if tiles <= capacity and k < 512 and blocks % 4 == 0:
        return single_cta.WIDE
    # When a few tiles force a second wave, 192 columns can fill both waves
    # with less work per pair. Avoid adding a third wave or excessive K padding.
    smaller = rows * math.ceil(n / 192)
    if capacity < tiles and smaller <= 2 * capacity and 2 * tiles <= 3 * capacity:
        for stages in ((6, 5) if blocks >= 128 else (5, 4)):
            if 25 * (-blocks % stages) <= blocks:
                active = capacity if blocks <= 128 else balanced_count(smaller, capacity)
                return PersistentSchedule(active, stages, full_cycles=True, block_n=192)
    if n % 256 and blocks >= 128 and tiles > capacity:
        # A long clipped tail benefits from the same deeper pipeline as
        # full N tiles. Keep static stage offsets only with <= 2% extra K.
        pairs = pair_count(tiles, capacity)
        if 50 * (-blocks % 5) <= blocks:
            return PersistentSchedule(pairs, 5, full_cycles=True)
        return PersistentSchedule(pairs, 6)
    if n % 256 or k < 512:
        return PersistentSchedule(pair_count(tiles, capacity), 4, full_cycles=blocks % 4 == 0, fast_wait=k >= 512)
    return None


def _large_gemm(m, n, k, tf32, fused, *, direct=False):
    if direct and not tf32:
        return direct_fp32(m, n, k, split=os.getenv("AIC_MM_SLICED_K", "1") == "1")
    if min(m, n) < 2048 or k < 512:
        return None
    if tf32:
        if m % 256 or n % 256:
            return None
        tiles = (m // 256) * (n // 256)
        # Long reductions amortize the extra A loads of a half-width final wave.
        pairs = pair_count(tiles, B200.sms // 2, prefer_split=k >= 4096)
        # For a deep rectangular grid a six-slot ring avoids repeating
        # padded K work on every wave.
        if m != n and k == 4096 and tiles >= 6 * pairs:
            return PersistentSchedule(pairs, 6)
        # Static stage addresses save division in both producer and MMA loops.
        # Limit the extra zero-filled K tiles to at most 2% of real work.
        blocks = k // 32
        if blocks >= 128 and tiles > pairs:
            stages = min((5, 6), key=lambda depth: -blocks % depth)
            if 50 * (-blocks % stages) <= blocks:
                return PersistentSchedule(pairs, stages=stages, full_cycles=True)
        # Short fused reductions measured faster without a separate readiness probe.
        return PersistentSchedule(pairs, stages=4 if tiles <= pairs else 6, fast_wait=not fused or k > 1024)
    if m % 64 == n % 128 == 0:
        return select_fp32(m, n, k)
    return None


def fallback_tile(m, n):
    blocks = math.ceil(m / DEFAULT_MM_TILE[0]) * math.ceil(n / DEFAULT_MM_TILE[1])
    return SMALL_MM_TILE if min(m, n) <= 64 or blocks <= 96 else DEFAULT_MM_TILE


def _sliced_tile(m, n, k):
    """Pick the smallest complete output tile whose grid fits in one wave."""
    if k % 64 or os.getenv("AIC_MM_SLICED_K", "1") != "1":
        return None
    for bm, bn in ((16, 32), (32, 32), (64, 32)):
        if m % bm == 0 and (m // bm) * (n // bn) <= B200.sms:
            return bm, bn
    return None


def _simt_tile(m, n, sliced):
    if sliced:
        bm, bn = sliced
        # Leave room for the reduction buffer in static shared memory.
        bk = 16 if bm == 64 else 32
        return SimtSchedule((bm, bn, bk, 4, 4), stages=2, pad_a=4, k_slices=4)
    if (m // 32) * (n // 32) <= B200.sms:
        return SimtSchedule((32, 32, 8, 2, 4), stages=2, pad_a=4)
    if m % 64 == n % 64 == 0:
        return _large_simt(m, n)
    return None


def _mma_plan(problem, sliced, *, fused):
    m, n, k = problem.m, problem.n, problem.k
    if (sliced and os.getenv("AIC_TC_SWZ", "1") == os.getenv("AIC_TC_LDM", "1") == "1"
            and os.getenv("AIC_TC_MBAR") != "1" and not os.getenv("AIC_TC_BAR_GROUP")):
        bm, bn = sliced
        if bm == 64 and n % 64 == 0 and min(m, n) > 64:
            bm, bn = 32, 64
        cfg = (bm, bn, 64, 1, bn // 32)
        stages = 4 if fused and (bm, bn) == (16, 32) and k >= 2048 else 3
        opts = dict(stages=stages, multistage=True, k_slices=4)
        if not fused and (bm, bn) == (64, 32) and min(m, n) == 64 and vectorization_enabled():
            opts["distributed_store"] = True
        return MmaSyncSchedule(cfg, opts)

    # Four warps per CTA improve reuse when 128x64 tiles nearly fill a wave.
    if m % 128 == n % 64 == 0 and k >= 256:
        blocks = (m // 128) * (n // 64)
        if 3 * B200.sms <= 4 * blocks <= 4 * B200.sms:
            return MmaSyncSchedule((128, 64, 32, 2, 2), dict(stages=3, multistage=True))

    blocks = ((m + 127) // 128) * ((n + 127) // 128)
    if blocks * 2 > B200.sms:
        return None
    tile = (32, 64, 32, 1, 2) if n % 64 == 0 else (64, 32, 32, 2, 1)
    stages = 2 if k <= 512 and n % 64 == 0 else 3
    return MmaSyncSchedule(tile, dict(stages=stages, multistage=stages == 3))


def tensor_core_overridden():
    return any(key.startswith("AIC_TC_") and value for key, value in os.environ.items())


def vector_templates_enabled(tf32):
    return os.getenv("AIC_VEC", "1") == "1" and not (tf32 and tensor_core_overridden())


def select_matmul(problem, *, tf32, allow_workspace=False, fused=False):
    """Return a CUDA schedule, or defer to the general selector."""
    m, n, k = problem.m, problem.n, problem.k
    if min(m, n) < 32 or k < 128:
        return None
    direct = allow_workspace and not fused
    enabled = vector_templates_enabled(tf32)
    if enabled and direct and tf32 and os.getenv("AIC_TMA_MULTICAST") != "1":
        schedule = _direct_tf32(m, n, k)
        if schedule:
            return schedule
    if m % 32 or n % 32 or k % 32:
        if (enabled and tf32 and not direct and not fused and n % 32 and n % 4 == k % 4 == 0
                and single_cta.fits_medium_grid(m, n, k) and not os.getenv("AIC_SELECT")):
            from .search import ranked_mma

            return next(iter(ranked_mma(problem)), None)
        return None
    if enabled:
        if fused and tf32 and min(m, n) >= 2048 and k >= 512 and os.getenv("AIC_TMA_MULTICAST") != "1":
            persistent = _direct_tf32(m, n, k)
            if isinstance(persistent, PersistentSchedule):
                return persistent
        # Full tiles can apply the pointwise operation before the TMA store.
        # Poly writeback cannot pack operands or reduce separate K planes.
        if fused and not tf32 and 1024 <= min(m, n) < 2048 and 512 <= k <= 2048:
            medium = direct_fp32(m, n, k, split=False)
            if medium is not None:
                return medium
        if fused and tf32 and m % 128 == n % 64 == 0:
            if single_cta.fits_medium_grid(m, n, k):
                return single_cta.LONG_K if single_cta.use_long_k(n, k) else single_cta.NARROW
            if (min(m, n) >= 2048 and n % 256 == 0 and k == 256
                    and (m // 128) * (n // 256) <= B200.sms):
                return single_cta.WIDE
        large = _large_gemm(m, n, k, tf32, fused, direct=direct)
        if isinstance(large, PersistentSchedule) and os.getenv("AIC_TMA_MULTICAST") == "1":
            return multicast_schedule(problem, large) or large
        if large is not None:
            return large
    if direct:
        split = standalone_split(problem, tf32=tf32)
        if split is not None:
            return split
    sliced = _sliced_tile(m, n, k)
    return _mma_plan(problem, sliced, fused=fused) if tf32 else _simt_tile(m, n, sliced)


def _large_simt(m, n, block=(64, 64, 8), parts=1):
    return SimtSchedule((*block, 8, 4), stages=2, pad_a=4, odd_row_xor=1,
                        wrap_prefetch=m * n >= 2048**2, parts=parts)


def standalone_split(problem, *, tf32):
    """Limit the temporary output planes to 4 MiB."""
    m, n, k = problem.m, problem.n, problem.k
    if (k % 256 or os.getenv("AIC_MM_SLICED_K", "1") != "1" or os.getenv("AIC_VEC", "1") != "1"):
        return None
    short, long = sorted((m, n))
    if not tf32 and short == 32 and long % 128 == 0 and 2048 <= long <= 4096 and k >= 1024:
        block = (32, 128, 8) if m < n else (128, 32, 8)
        return _large_simt(m, n, block, parts=8)
    if m % 64 or n % 64:
        return None
    blocks = (m // 64) * (n // 64)
    if blocks == 0 or blocks > 64:
        return None
    if tf32:
        if blocks > 16 or k < 4096 or any(os.getenv(key) for key in ("AIC_TC_ASMCP", "AIC_TC_RTSTRIDE",
                "AIC_TC_UROFF", "AIC_TC_MBAR", "AIC_TC_BAR_GROUP", "AIC_TC_SWZ", "AIC_TC_LDM")):
            return None
        return MmaSyncSchedule((64, 64, 32, 2, 2), dict(stages=3, multistage=True), parts=8)
    if blocks <= 16 and k >= 4096:
        return _large_simt(m, n, parts=16)
    if 32 < blocks <= 64 and k >= 512:
        return _large_simt(m, n, parts=4)
    return None


def split_epilogue(problem, *, tf32):
    """Only use a reduction workspace for small long-K or sparse FP32 waves."""
    if (not vector_templates_enabled(tf32) or os.getenv("AIC_MM_SLICED_K", "1") != "1"
            or any(os.getenv(key) for key in ("AIC_MM_TILE", "AIC_MM_OPT", "AIC_SELECT"))):
        return None
    m, n, k = problem.m, problem.n, problem.k
    if k >= 4096 and m * n <= 256**2:
        return standalone_split(problem, tf32=tf32)
    if not tf32 and min(m, n) >= 2048 and m % 64 == n % 128 == 0:
        return split_fp32(m, n, k)
    return None


def admit_original_epilogue(kinds, shapes, *, tf32):
    """Measured FP32 library root + AIC suffix. The smaller case regressed cold."""
    return (not tf32 and kinds == ("addmm", "add", "relu")
            and shapes == ((256,), (256, 4096), (4096, 256), (256, 256)))


def direct_epilogue(problem, *, tf32):
    """Restrict direct dispatch to the measured long-K product."""
    if (problem.m, problem.n, problem.k) != (256, 256, 4096):
        return None
    schedule = split_epilogue(problem, tf32=tf32)
    if tf32 or schedule is None:
        return schedule
    # 512 CTAs overlap cold operand loads at the cost of an 8 MiB workspace.
    return replace(schedule, parts=32, vector_load=True, wrap_prefetch=True)
