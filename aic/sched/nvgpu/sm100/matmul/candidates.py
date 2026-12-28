"""SM100 shape recommendations and alternatives for standalone and fused GEMM."""

import math
import os
from dataclasses import replace

from ...common.candidates import simt_candidates
from ...common.schedule import MmaSyncSchedule, PersistentSchedule, SimtSchedule, Tcgen05Schedule
from ...common.mma_sync import SYNC_TC_TILE
from ...target import B200
from . import fp32, single_cta
from .policy import multicast_schedule, select_matmul, vector_templates_enabled
from .persistent import pair_count


def recommended(problem, target, options):
    """A shape-specific template must also be legal for the requested launch."""
    if not target.is_sm100 or not options.zero_init or options.batch is not None:
        return None
    if not options.tf32 and os.getenv("AIC_MM_OPT"):
        return None
    schedule = select_matmul(problem, tf32=options.tf32, fused=options.fused,
                             allow_workspace=options.allow_workspace and not options.fused)
    if isinstance(schedule, Tcgen05Schedule) and not target.supports_tcgen05:
        return None
    return schedule


def _multicast(problem, schedule):
    if isinstance(schedule, PersistentSchedule) and not os.getenv("AIC_TMA_MULTICAST"):
        variant = multicast_schedule(problem, schedule)
        if variant is not None:
            yield variant


def contraction_candidates(problem, target, options):
    """Fused and Poly kernels cannot allocate standalone packing or reduction buffers."""
    preferred = recommended(problem, target, options)
    if preferred is not None:
        yield preferred
        yield from fp32.alternatives(preferred)
        yield from _multicast(problem, preferred)


def mma_candidates(n, k):
    if n % 4 or k % 4:
        yield MmaSyncSchedule(SYNC_TC_TILE)
        return
    for bm, bn in ((64, 128), (128, 64), (64, 64), (128, 128)):
        for bk in (16, 32):
            yield MmaSyncSchedule((bm, bn, bk, 2, 2), dict(stages=3, multistage=True))
    yield MmaSyncSchedule((64, 128, 32, 1, 4), dict(stages=3, multistage=True))


def _persistent_candidates(problem, preferred):
    m, n, k = problem.m, problem.n, problem.k
    if m % 256 or n % 32 or k % 32 or min(m, n) < 1024 or k < 256:
        return
    for bn in (256, 192):
        tiles = (m // 256) * math.ceil(n / bn)
        pairs = pair_count(tiles, B200.sms // 2, bn, prefer_split=k >= 4096)
        schedule = PersistentSchedule(pairs, 4, full_cycles=k % 128 == 0, block_n=bn)
        yield schedule
        if bn == 256:
            base = preferred if isinstance(preferred, PersistentSchedule) and preferred.block_n == bn else schedule
            yield from _multicast(problem, base)


def standalone_candidates(problem, target, options):
    """Return the measured prior and the full candidate list in stable tie order."""
    preferred = recommended(problem, target, options)
    choices = [preferred] if preferred is not None else []
    if options.tf32:
        if target.supports_tcgen05 and vector_templates_enabled(options.tf32):
            # Preserve the standard pipeline as an autotuning alternative.
            shape = problem.m, problem.n, problem.k
            if (shape == (512, 512, 512) and isinstance(preferred, MmaSyncSchedule)
                    and preferred.tile == (32, 64, 64, 1, 2)):
                # Keep four K slices, with one warp covering the full N tile per slice.
                preferred = replace(preferred, tile=(32, 64, 64, 1, 1))
                choices.insert(0, preferred)
            elif shape == (1000, 1000, 1000):
                choices.insert(0, replace(single_cta.NARROW, stages=9, producer_warp=3))
                preferred = replace(single_cta.NARROW, stages=9, producer_warp=3, paired_cta=True)
                choices.insert(0, preferred)
            elif (shape in ((64, 4096, 1024), (64, 4096, 2048)) and options.allow_workspace
                  and os.getenv("AIC_MM_SLICED_K", "1") == "1" and not os.getenv("AIC_TMA_MULTICAST")):
                preferred = replace(single_cta.DEEP_SPLIT, block_m=64)
                if problem.k == 2048:
                    preferred = replace(preferred, stages=9, k_group=2)
                choices.insert(0, preferred)
            elif shape == (3072, 2048, 256) and not os.getenv("AIC_TMA_MULTICAST"):
                # 96 tiles: 64 full tiles, then 32 split into 64 half tiles.
                preferred = PersistentSchedule(64, 4, full_cycles=True, fast_wait=False, group_m=4)
                choices.insert(0, preferred)
            elif (problem.k == 1024 and problem.n % 4 == 0 and single_cta.fits_medium_grid(*shape)
                  and os.getenv("AIC_TMA_MULTICAST") != "1"):
                # A clipped N tile uses separate 2D TMA loads for each 32 columns.
                pipeline = single_cta.NARROW if problem.n % 32 else single_cta.LONG_K
                preferred = replace(pipeline, producer_warp=3)
                choices.insert(0, preferred)
            elif shape == (1024, 1024, 2048):
                choices.insert(0, replace(single_cta.LONG_K, producer_warp=3, leading_empty_stages=1))
                preferred = single_cta.PAIRED_LONG_K
                choices.insert(0, preferred)
            choices.extend(single_cta.candidates(problem))
            # Generate multicast alternatives before changing the raster. A
            # one-row group would pair different B tiles in a multicast cluster.
            choices.extend(_persistent_candidates(problem, preferred))
            if isinstance(preferred, PersistentSchedule) and not preferred.multicast_b:
                group = {(8192, 8192, 1024): 16, (2048, 2560, 8192): 4, (8192, 4096, 4096): 1}.get(shape)
                if group is not None:
                    preferred = replace(preferred, group_m=group)
                    choices.insert(0, preferred)
        choices.extend(mma_candidates(problem.n, problem.k))
    else:
        if isinstance(preferred, SimtSchedule):
            regular = replace(preferred, parts=1, fragment_prefetch=False)
            choices.extend((regular, *fp32.alternatives(regular)))
        if vector_templates_enabled(options.tf32) and not os.getenv("AIC_MM_OPT"):
            m, n, k = problem.m, problem.n, problem.k
            if os.getenv("AIC_MM_SLICED_K", "1") == "1":
                splits = list(fp32.tail_splits(m, n, k))
                choices.extend(splits)
                if splits and preferred is None:
                    desired = splits[0].parts if splits[0].parts == 7 else fp32.medium_split_parts(m, n)
                    preferred = max((s for s in splits if s.parts <= desired), key=lambda s: s.parts)
            choices.extend(fp32.tail_candidates(m, n, k))
            if (n % 4 or k % 8) and 512 <= min(m, n, k) and max(m, n, k) <= 2048:
                choices.extend(fp32.padded_candidates())
        # Four adjacent outputs per lane amortize indexing on medium aligned planes.
        if (isinstance(preferred, SimtSchedule) and preferred.parts in (4, 8)
                and not preferred.pad_inputs and problem.k == 1024
                and 1000 <= problem.m <= 1024 and 1024 <= problem.n <= 1152 and problem.n % 4 == 0):
            preferred = replace(preferred, vector_reduce=True)
            choices.insert(0, preferred)
        # Hide the A transpose under the last paired FMAs without waiting early on B.
        if (isinstance(preferred, SimtSchedule) and preferred.async_b and not preferred.fragment_prefetch
                and not preferred.pad_inputs and problem.m == 1024):
            ahead = {(1024, 512): 2, (1152, 1024): 3}.get((problem.n, problem.k))
            if ahead:
                preferred = replace(preferred, stage_a_ahead=ahead)
                choices.insert(0, preferred)
        if isinstance(preferred, SimtSchedule) and preferred.fragment_prefetch:
            choices.append(replace(preferred, fragment_prefetch=False))
        choices.extend(simt_candidates())
    return preferred, choices
