"""FP32 collectives. Every participating warp must execute with all lanes active."""

import math

from aic.core.dtypes import float32, index
from aic.core.dialects import arith, gpu, memref
from aic.core.dialects.arith import ICmp
from aic.problems.reduction import ReductionOp


_OPERATIONS = {
    ReductionOp.SUM: (arith.addf, 0.0),
    ReductionOp.MAXIMUM: (arith.maximumf, -math.inf),
}


def identity(b, op):
    return b.f32(_OPERATIONS[op][1])


def combine(b, op, x, y):
    return _OPERATIONS[op][0](b, x, y)


def warp_reduce(b, value, op, stride=1, *, group=32):
    """Reduce lanes sharing lane % stride inside each aligned subgroup."""
    if stride not in (1, 2, 4, 8, 16, 32):
        raise ValueError("warp reduction stride must divide 32")
    if group not in (2, 4, 8, 16, 32) or stride > group:
        raise ValueError("invalid warp subgroup")
    offset = group // 2
    while offset >= stride:
        peer = gpu.shuffle(b, gpu.ShuffleMode.XOR, value, b.i32(offset), b.i32(32), float32)[0]
        value = combine(b, op, value, peer)
        offset //= 2
    return value


def block_reduce(b, value, op, thread, warps, scratch=None, *, compact=True):
    """One result per CTA, broadcast to every lane. Use fresh scratch per call."""
    partial = warp_reduce(b, value, op)
    if warps == 1:
        return partial
    lane = arith.remui(b, thread, 32, index)
    warp = arith.divui(b, thread, 32, index)
    b.if_(arith.cmpi(b, ICmp.EQ, lane, 0, index), lambda: memref.store(b, partial, scratch, [warp]))
    gpu.barrier(b)
    if compact and warps & (warps - 1) == 0:
        # Repeat the same partials in each subgroup so every lane gets the result.
        slot = arith.remui(b, lane, warps, index)
        return warp_reduce(b, memref.load(b, scratch, [slot]), op, group=warps)
    value = b.if_(arith.cmpi(b, ICmp.ULT, lane, warps, index),
                  lambda: memref.load(b, scratch, [lane]), lambda: identity(b, op), [float32])
    return warp_reduce(b, value, op)
