"""Shared mma.sync tiles for batched contractions and manual schedules."""

import math
import os

from ...strategy import TilingMode, tiling_mode
from .matmul import tile_override

# (BM, BN, BK, WARPS_M, WARPS_N, stages, multistage)
TC_CANDIDATES = (
    (128, 128, 16, 2, 2, 4, 1),
    (128, 64, 32, 2, 2, 2, 0),
)


SYNC_TC_TILE = (128, 128, 32, 2, 4)


def tensor_core_candidates(N, K):
    if K % 4 or N % 4:
        yield SYNC_TC_TILE, {}
        return
    for tile in TC_CANDIDATES:
        yield tile[:5], dict(stages=tile[5], multistage=bool(tile[6]))


def select_batched(B, M, N, K, *, sms):
    """(tile, stages, opts) for batched GEMMs that the square-matrix table does not fit: few rows or columns per matrix
    (attention decode: M or N is the head count) or too few blocks to fill the GPU, where the reduction axis is split.
    None selects the regular tile."""
    if K % 4 or N % 4:
        return None
    BM = 128 if M > 64 else 64 if M > 32 else 32
    BN, BK, WM, WN, opts = 128, 16, 2, 2, {}
    if N <= 16 and M >= 128:                       # tall-skinny scores GEMM (S x heads): one 16-column tile
        BM, BN, BK, WM, WN = 128, 16, 32, 4, 1
    blocks = B * math.ceil(M / BM) * math.ceil(N / BN)
    small = M <= 64 or N <= 16 or blocks < 2 * sms
    if not small:
        return None
    if BN % 32:
        opts["swizzle"] = False
    if blocks < 2 * sms and K >= 2048:          # shorter K: the zero fill and the red.add cost more than the idle SMs
        want = math.ceil(4 * sms / blocks)
        tiles = K // BK
        best = 1
        for d in range(1, min(want, 32, K // 512) + 1):
            if tiles % d == 0:
                best = d
        if best > 1:
            opts["splitk"] = best
    return (BM, BN, BK, WM, WN), 4, opts


def tensor_core_tile(M, N, K, *, target, batch=None):
    override = tile_override("AIC_TC_TILE")
    if override:
        return override, {}
    mode = tiling_mode()
    if mode == TilingMode.AUTOTUNE:
        raise ValueError("autotune requires FP32 matmul or a zero-initialized non-batched TF32 contraction")
    if batch is not None and os.getenv("AIC_BATCH_SEL", "1") == "1" and mode != TilingMode.ISL:
        batched = select_batched(batch, M, N, K, sms=target.profile.sms)
        if batched:
            tile, stages, opts = batched
            return tile, dict(stages=stages, multistage=True, **opts)
    return next(tensor_core_candidates(N, K))
