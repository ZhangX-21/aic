"""Check the selected FP8 tile and its architecture-specific storage."""
from aic.sched.nvgpu.sm100.matmul.fp8 import Fp8Schedule

from ..common.fp8 import validate_fp8_tile
from .storage import pair_storage, single_storage


def validate_fp8(schedule: Fp8Schedule, shape, scaled=False):
    group, stages, tile = schedule.cta_group, schedule.stages, schedule.tile
    validate_fp8_tile(group, stages, tile, shape, scaled)
    if group == 1:
        single_storage(tile[1], stages)
    elif group == 2:
        pair_storage(tile[1], stages, scaled == "block")
