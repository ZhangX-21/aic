"""Select resident workers and tiles per worker for paged MQA."""


from aic.sched.nvgpu.target import B200


def validate_occupancy(occupancy):
    if occupancy is not None and (type(occupancy) is not int or occupancy not in (1, 2, 3)):
        raise ValueError("invalid CTA target")


def pmqa_schedule(p, sms, occupancy):
    validate_occupancy(occupancy)
    if occupancy is not None:
        return occupancy, False
    short = sms == B200.sms and p.width == 4096 and p.rows in (8, 16)
    return (1 if short else 2), sms == B200.sms and p.rows * p.width >= 131072


def pmqa_tiles(p, blocks, sms, occupancy, persistent, limit):
    ctas = max(1, min(blocks, occupancy * sms // p.rows))
    persistent = persistent and limit == 4
    tiles = 4 if persistent else min(limit, -(-blocks // ctas))
    # Unroll only when each producer makes a single pass through its ring.
    unroll = persistent and p.width <= ctas * tiles * 128
    return ctas, tiles, persistent, unroll
