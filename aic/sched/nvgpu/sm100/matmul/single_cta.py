"""SM100 single-CTA TF32 pipelines shared by shape selection, search and lowering."""

import math
import os
from dataclasses import replace

from ...common.schedule import SingleCtaSchedule
from ...target import B200

NARROW = SingleCtaSchedule(64, 8, 2)
LONG_K = SingleCtaSchedule(64, 9, 3)
PAIRED_LONG_K = SingleCtaSchedule(64, 14, 2, producer_warp=3, paired_cta=True, elect_lane=True)
MEDIUM = SingleCtaSchedule(128, 4, 1)
# Four K partitions cover one SM wave. Extra stages hide TMA latency
# without displacing a second resident CTA on these grids.
DEEP_SPLIT = SingleCtaSchedule(128, 7, 1, parts=4)
WIDE = SingleCtaSchedule(256, 4, 1)

# Only the smaller standard pipelines participate in packing and Split-K.
WORKSPACE_PIPELINES = (NARROW, MEDIUM)
PIPELINES = (LONG_K, *WORKSPACE_PIPELINES, WIDE)
MAX_K = 2048


def supports_pipeline(schedule):
    """Launch options do not change the emitted pipeline geometry."""
    if schedule.elect_lane:
        return schedule == PAIRED_LONG_K
    if schedule.leading_empty_stages:
        return schedule == replace(LONG_K, producer_warp=3, leading_empty_stages=1)
    if schedule.block_m != 128:
        return schedule in (replace(DEEP_SPLIT, block_m=64),
                            replace(DEEP_SPLIT, block_m=64, stages=9, k_group=2))
    if schedule.paired_cta:
        return schedule == replace(NARROW, stages=9, producer_warp=3, paired_cta=True)
    if schedule.producer_warp:
        standard = replace(schedule, producer_warp=0)
        return schedule.producer_warp == 3 and standard in (LONG_K, NARROW, replace(NARROW, stages=9))
    if schedule == DEEP_SPLIT:
        return True
    return any((s.block_n, s.stages, s.k_group) == (schedule.block_n, schedule.stages, schedule.k_group)
               for s in PIPELINES)


def use_long_k(n, k):
    return k >= 1024 and n % 32 == k % 32 == 0


def fits_medium_grid(m, n, k):
    tiles = math.ceil(m / 128) * math.ceil(n / NARROW.block_n)
    return min(m, n) >= 960 and tiles <= B200.sms and 512 <= k <= MAX_K


def candidates(problem):
    m, n, k = problem.m, problem.n, problem.k
    if n % 4 or k % 4:
        if 512 <= min(m, n, k) and max(m, n, k) <= MAX_K:
            for pipeline in WORKSPACE_PIPELINES:
                yield replace(pipeline, pad_inputs=True)
        return
    if min(m, n) < 64 or not 256 <= k <= MAX_K:
        return
    for pipeline in PIPELINES:
        if pipeline == LONG_K and not use_long_k(n, k):
            continue
        if pipeline.block_n <= 2 * n:
            yield pipeline
    if os.getenv("AIC_MM_SLICED_K", "1") != "1" or m * n % 512:
        return
    if m == 64 and 3584 <= n <= 4096 and n % 128 == 0 and k in (1024, 2048):
        yield DEEP_SPLIT
    for parts in (2, 4):
        if m * n * parts * 4 > 4 * 1024**2 or k < parts * 256:
            continue
        for pipeline in WORKSPACE_PIPELINES:
            blocks = math.ceil(m / 128) * math.ceil(n / pipeline.block_n) * parts
            if blocks <= B200.sms and k % (32 * pipeline.k_group * parts) == 0:
                yield replace(pipeline, parts=parts)
