"""SIMT register tiles shared by CUDA schedules."""

# FP32 uses per-thread register tiles (RM, RN). Tensor-core tiles encode warp counts instead.
SMALL_MM_TILE = (64, 64, 8, 4, 4)
DEFAULT_MM_TILE = (128, 128, 8, 8, 8)
MM_TILES = (
    DEFAULT_MM_TILE,
    (128, 64, 8, 8, 4),
    (64, 128, 8, 4, 8),
    SMALL_MM_TILE,
    (32, 32, 4, 4, 4),
)


def simt_candidates(*, swap_ab=False):
    """Include transposed layouts only for contractions that can bind them."""
    from .schedule import SimtSchedule

    for tile in MM_TILES:
        yield SimtSchedule(tile)
        if swap_ab and tile[0] != tile[1]:
            yield SimtSchedule(tile, swap_ab=True)
