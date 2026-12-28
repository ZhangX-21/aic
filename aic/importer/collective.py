"""Logical collective tensors, independent of peer addresses and synchronization."""
import torch

from aic.core.dtypes import bfloat16, int32
from aic.core.dialects.affine_map import affine_map, dim
from .common import Rows


def import_push(problem, *, broadcast):
    """Rank zero supplies broadcast. Gather concatenates sources in rank order."""
    world, elements = problem.world, problem.elements
    if any(type(n) is not int or n <= 0 for n in (world, elements)):
        raise ValueError("expected positive integer rank and element counts")
    if problem.dtype != (int32 if broadcast else bfloat16):
        raise ValueError("unexpected push payload type")
    em = Rows("broadcast" if broadcast else "gather", elements)
    if broadcast:
        shape = [elements]
        dtype = torch.int32
        em.constants["source"] = "0"
    else:
        shape = [world, elements]
        dtype = torch.bfloat16
    payload = em.operand(shape, dtype)
    start = len(em.lines)
    axes = affine_map(len(shape) + 1, [dim(i + 1) for i in range(len(shape))])
    result = em.map([world, *shape], lambda b, v, _: v, dtype, [payload], [axes])
    return em.finish(start, result)


def import_oneshot(problem):
    """Source-ordered FP32 addition with one BF16 rounding and rank replication."""
    from aic.core.dialects import arith
    from .compute import pointwise

    if any(type(n) is not int or n <= 0 for n in (problem.world, problem.rows, problem.width)):
        raise ValueError("expected positive integer reduction dimensions")
    shape = [problem.rows, problem.width]
    em = Rows("oneshot", problem.rows)
    shards = [em.operand(shape, torch.bfloat16) for _ in range(problem.world)]
    start = len(em.lines)
    total = shards[0]
    for shard in shards[1:]:
        total = pointwise(em, arith.addf, total, shard)
    rounded = pointwise(em, lambda b, x: x, total, dtype=torch.bfloat16)
    result = em.map([problem.world, *shape], lambda b, v, _: v, torch.bfloat16,
                    [rounded], [affine_map(3, [dim(1), dim(2)])])
    return em.finish(start, result)
