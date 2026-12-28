"""Common CUDA tile selection for explicit modes and conservative fallbacks."""

from ...strategy import TilingMode, manual_override, tiling_mode
from .candidates import DEFAULT_MM_TILE, MM_TILES


def tile_override(key):
    raw = manual_override(key)
    if not raw:
        return None
    tile = tuple(map(int, raw.split(",")))
    if len(tile) != 5 or min(tile) <= 0:
        raise ValueError(f"{key} requires five positive integers")
    return tile


def matmul_tile(M, N, K, *, accumulate=False, default=DEFAULT_MM_TILE, tune=None):
    override = tile_override("AIC_MM_TILE")
    if override:
        return override
    mode = tiling_mode()
    if mode == TilingMode.HEURISTIC:
        fits = (t for t in MM_TILES if t[0] <= M and t[1] <= N and t[2] <= K)
        return next(fits, MM_TILES[-1])
    if mode == TilingMode.ISL:
        from ...isl_select import select_f32

        return select_f32(M, N, K, MM_TILES)
    if mode == TilingMode.AUTOTUNE:
        if tune is None:
            raise ValueError("autotune requires a timing callback")
        return tune(M, N, K, MM_TILES, accumulate)
    return default
