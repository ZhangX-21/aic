"""MLA split attention with independently padded top-k and window lists."""
import torch

from aic.core.dialects import arith as a, bufferization, math
from aic.core.dialects.affine_map import affine_map, dim, identity_map
from aic.core.dialects.arith import ICmp
from aic.core.dtypes import bfloat16, float32, int16, int32
from aic.core.ir.builder import Value
from ..common import Rows, float_literal, memref_type
from ..compute import pointwise, reduction
from ..attention import contract, merge_partials
from .pmqa import _coord, _fp8, _read, _scale


def _rope(b, byte, offset):
    low = a.cast(b, byte(offset), int16)
    high = a.cast(b, byte(a.addi(b, offset, 1)), int16)
    return a.bitcast(b, a.ori(b, low, a.shli(b, high, 8)), int16, bfloat16)


def import_mla_partial(p, *, core, regions):
    batch, rows, k, window, scale = p.batch, p.rows, p.topk, p.window, p.scale
    c = Rows("mla_core" if core else "mla_partial", batch)
    qn = c.operand([batch, 16, 512], torch.bfloat16)
    qr = c.operand([batch, 16, 64], torch.bfloat16)
    kv = c.typed(c.operand([rows, 656], torch.uint8))
    top = c.typed(c.operand([batch, k], torch.int32))
    tl = c.operand([batch], torch.int32)
    win = c.typed(c.operand([batch, window], torch.int32))
    wl = c.operand([batch], torch.int32)
    sink = c.operand([16]) if core else None
    start = len(c.lines)
    split = (k + 63) // 64
    tiles = split + (window + 63) // 64
    keys = [batch, tiles, 64]
    logits = [batch, tiles, 16, 64]
    out = [batch, tiles, 16, 512]
    factor = a.const(c, float_literal(scale))
    neg = a.const(c, "0xFF800000")
    zero = a.const(c, 0.)

    def lookup(b, nt, nw, _):
        row, tile, lane = (_coord(b, i) for i in range(3))
        first = a.cmpi(b, ICmp.SLT, tile, split)
        pos = a.addi(b, a.muli(b, tile, 64), lane)
        local = a.subi(b, pos, split * 64)

        def candidate(table, length, size, slot):
            live = a.andi(b, a.cmpi(b, ICmp.ULT, slot, size), a.cmpi(b, ICmp.SLT, slot, length))
            safe = a.select(b, live, slot, a.const(b, 0, int32), int32)
            value = _read(b, table, row, safe)
            valid = a.andi(b, live, a.cmpi(b, ICmp.ULT, value, rows))
            return a.select(b, valid, value, a.const(b, -1, int32), int32)

        return a.select(b, first, candidate(top, nt, k, pos), candidate(win, nw, window, local), int32)

    ids = c.map(keys, lookup, torch.int32, (tl, wl), (affine_map(3, [dim(0)]),) * 2)

    def decode(b, token, _, *, rope=False):
        d = _coord(b, 3)
        valid = a.cmpi(b, ICmp.SGE, token, 0)
        row = a.select(b, valid, token, a.const(b, 0, int32), int32)

        def byte(offset):
            return _read(b, kv, row, offset)

        if rope:
            value = _rope(b, byte, a.addi(b, a.muli(b, d, 2), 528))
            x = a.extf(b, value, bfloat16, float32)
        else:
            offset = a.addi(b, a.muli(b, a.divui(b, d, 128), 4), 512)
            x = a.mulf(b, _fp8(b, byte(d)), _scale(b, byte, offset))
        return a.truncf(b, a.select(b, valid, x, zero), float32, bfloat16)

    token_map = affine_map(4, [dim(i) for i in range(3)])
    nope = c.map([*keys, 512], decode, torch.bfloat16, (ids,), (token_map,))
    rope = c.map([*keys, 64], lambda b, t, y: decode(b, t, y, rope=True),
                 torch.bfloat16, (ids,), (token_map,))
    axes = ((0, 2, 4), (0, 1, 3, 4))
    dot = contract(c, qn, nope, logits, axes)
    dot = contract(c, qr, rope, logits, axes, dot[0])

    def score(b, x, token, _):
        return a.select(b, a.cmpi(b, ICmp.SGE, token, 0), a.mulf(b, x, factor), neg)

    scores = c.map(logits, score, inputs=(dot, ids),
                   maps=(identity_map(4), affine_map(4, [dim(i) for i in (0, 1, 3)])))
    peak = reduction(c, a.maxnumf, scores, [3])
    mx = pointwise(c, lambda b, x: a.select(b, a.cmpf(b, a.FCmp.OEQ, x, neg), zero, x), peak)

    def probability(b, x, m, _):
        exponent = a.mulf(b, a.subf(b, x, m), a.const(b, "0x3FB8AA3B"))
        return Value(math.exp2(b, exponent), float32)

    prob = c.map(logits, probability, inputs=(scores, mx), maps=(identity_map(4), token_map))
    sums = reduction(c, a.addf, prob, [3])
    high = pointwise(c, lambda b, x: x, prob, dtype=torch.bfloat16)
    low = pointwise(c, a.subf, prob, high, dtype=torch.bfloat16)
    axes = ((0, 1, 2, 4), (0, 1, 4, 3))
    part = contract(c, high, nope, out, axes)
    part = contract(c, low, nope, out, axes, part[0])
    results = [part, mx, sums]
    if core:
        results.append(merge_partials(c, part, mx, sums, sink, direct=True))
    if regions:
        return c.finish(start, *results)
    for value, shape in results:
        arg = c.fresh("out"), memref_type(shape, c.dtype_of(value))
        c.args.append(arg)
        bufferization.materialize_in_destination(c, c.typed((value, shape)), arg)
    return c.module(c.kind, c.args)
