"""Physical plans and validation for SM100 paged MQA."""

from dataclasses import dataclass

from aic.problems.mla.pmqa import PmqaProblem
from aic.sched.nvgpu.sm100.mla.pmqa import pmqa_schedule, pmqa_tiles


@dataclass(frozen=True)
class PmqaPlan:
    problem: PmqaProblem
    ctas: int
    tiles: int
    grid: tuple
    query: int
    barrier: int
    slot: int
    weights: int
    smem: int
    block: tuple
    columns: int
    barriers: tuple = ()
    unroll_producer: bool = False

    @property
    def persistent(self):
        return bool(self.barriers)


def lower_pmqa(p: PmqaProblem, sms, occupancy, limit):
    if (any(type(v) is not int for v in (p.rows, p.width, p.table_stride, p.out_stride, sms, limit))
            or not 1 <= p.rows <= 32 or not 1 <= p.width <= 2**20 or p.out_stride * p.rows >= 2**31
            or p.table_stride * p.rows + p.width >= 2**31 or not 1 <= limit <= 4):
        raise ValueError("unsupported paged MQA dimensions")
    occupancy, persistent = pmqa_schedule(p, sms, occupancy)
    if min(p.rows, p.width, sms, occupancy, limit) < 1 or p.out_stride < p.width or p.table_stride < 0:
        raise ValueError("invalid paged MQA dimensions")
    # A zero table stride shares one request across all verify tokens.
    blocks = (p.width + 127) // 128
    ctas, tiles, persistent, unroll = pmqa_tiles(p, blocks, sms, occupancy, persistent, limit)
    grid = (max(ctas, -(-blocks // tiles)), p.rows, 1)
    # K tiles followed by Q, two 8-byte barriers, TMEM slot and 64 FP32 weights.
    query = tiles * 128 * 128
    barrier = query + 64 * 128
    weights = barrier + 32
    ready = weights + 256
    if persistent:
        # Three arrays of four 8-byte mbarriers, indexed by pipeline slot.
        return PmqaPlan(p, ctas, tiles, (ctas, p.rows, 1), query, barrier, barrier + 16, weights,
                        ready + 96 + 1024, (192, 1, 1), 256, (ready, ready + 32, ready + 64), unroll)
    return PmqaPlan(p, ctas, tiles, grid, query, barrier, barrier + 16, weights,
                    ready + 1024, (128, 1, 1), 128)


def map_layouts(rows, pages):
    """The cache has 64 vectors of codes and two of scales per page."""
    return tuple((0, (128, count), (128,), (128, 64), 3, 0) for count in (rows * 64, pages * 66))
