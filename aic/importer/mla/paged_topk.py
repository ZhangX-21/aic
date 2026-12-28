"""Paged selection with forced prefix and suffix, followed by physical page translation."""
import torch

from aic.core.dialects import arith as a
from aic.core.dialects.arith import ICmp
from aic.core.dtypes import float32, int32
from .pmqa import PagedCall, _coord, _read


def import_paged_topk(tensors, initial, local, *, regions):
    """Define one legal ordering. Long rows expose a set, including arbitrary cutoff ties."""
    c = PagedCall(tensors)
    shape = tensors[0].shape
    inf = a.const(c.em, "0x7F800000")
    scores, lengths, pages = c.inputs

    def masked(b, x, length, _):
        pos = _coord(b, 1)
        forced = a.ori(b, a.cmpi(b, ICmp.SLT, pos, initial),
                       a.cmpi(b, ICmp.SGE, pos, a.subi(b, length, local)))
        bits = a.bitcast(b, a.select(b, forced, inf, x), float32, int32)
        sign = a.shrsi(b, bits, 31)
        return a.xori(b, bits, a.ori(b, sign, -(1 << 31)))

    keys = c.stage("bi", shape, [("bi", scores), ("b", lengths)], masked, dtype=torch.int32)

    def rank(b, x, y, length, count):
        i, j = _coord(b, 1), _coord(b, 2)
        earlier = a.cmpi(b, ICmp.SLT, j, i)
        tied = a.andi(b, a.cmpi(b, ICmp.EQ, y, x), earlier)
        better = a.ori(b, a.cmpi(b, ICmp.UGT, y, x), tied)
        precedes = a.select(b, a.cmpi(b, ICmp.SLE, length, 2048), earlier, better, earlier.ty)
        valid = a.andi(b, precedes, a.cmpi(b, ICmp.SLT, j, length))
        return a.addi(b, count, a.cast(b, valid, int32))

    ranks = c.stage("bi", shape, [("bi", keys), ("bj", keys), ("b", lengths)], rank,
                    dtype=torch.int32, reduce="j", init=a.const(c.em, 0, int32))

    def emit(b, order, length, prev):
        row, slot, i = (_coord(b, n) for n in range(3))
        valid = a.andi(b, a.cmpi(b, ICmp.SLT, i, length), a.cmpi(b, ICmp.EQ, slot, order))
        page = _read(b, pages, row, a.divui(b, i, 64))
        pos = a.addi(b, a.muli(b, page, 64), a.remui(b, i, 64))
        return a.select(b, valid, pos, prev, int32)

    out = (shape[0], 2048)
    selected = c.stage("bs", out, [("bi", ranks), ("b", lengths)], emit, dtype=torch.int32,
                       reduce="i", init=a.const(c.em, -1, int32))
    return c.finish("paged_topk", [(selected, out, torch.int32)], regions)
