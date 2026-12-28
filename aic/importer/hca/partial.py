"""V4 attention. All intermediate tensors are logical, including the per-tile write mask."""
import torch

from aic.core.dialects import arith as a, bufferization, linalg, math, tensor
from aic.core.dialects.affine_map import affine_map, dim, identity_map
from aic.core.dtypes import bfloat16, float32, float8_e4m3fn, index, int8, int16, int32, int64
from aic.core.ir.builder import Value
from ..attention import contract
from ..common import Rows, NEG_INF, float_literal, memref_type
from ..compute import pointwise, reduction


def _coordinates(b, n):
    return [linalg.index(b, i) for i in range(n)]


def _query(em, q, freq, pos):
    def square(b, x):
        return a.mulf(b, x, x)

    sums = reduction(em, a.addf, pointwise(em, square, q), [2])

    def inverse(b, x):
        mean = math.fma(b, x, a.const(b, 1. / 512), a.const(b, float_literal(1e-6)))
        return a.divf(b, a.const(b, 1.), math.sqrt(b, mean))

    inv = em.typed(pointwise(em, inverse, sums))
    data = em.typed(q)

    def rotate(b, _):
        t, h, j = _coordinates(b, 3)
        scale = tensor.extract(b, inv, [t, h])
        row = a.cast(b, tensor.extract(b, pos, [t]), index)
        tail = a.cmpi(b, a.ICmp.UGE, j, 448)
        offset = a.remui(b, j, 64)
        pair = a.muli(b, a.divui(b, offset, 2), 2)
        c = tensor.extract(b, freq, [row, pair])
        s = tensor.extract(b, freq, [row, a.addi(b, pair, 1)])
        even = a.cmpi(b, a.ICmp.EQ, offset, pair)

        def norm(col):
            x = tensor.extract(b, data, [t, h, col])
            return a.mulf(b, a.extf(b, x, bfloat16, float32), scale)

        v = norm(j)
        cross = a.mulf(b, norm(a.xori(b, j, 1)), s)
        y = math.fma(b, v, c, a.select(b, even, a.negf(b, cross), cross))
        return a.truncf(b, a.select(b, tail, y, v), float32, bfloat16)

    return em.map(q[1], rotate, torch.bfloat16)


def _cache(em, caches, ids, lengths, p):
    def slot(b, _):
        t, tile, lane = _coordinates(b, 3)
        window = a.cmpi(b, a.ICmp.ULT, tile, 2)
        values = []
        for i, (page, count) in enumerate(((p.layout[0], 2), (p.layout[1], p.tiles - 2))):
            local = tile if not i else a.subi(b, tile, 2)
            k = a.addi(b, a.muli(b, a.remui(b, local, count), 64), lane)
            length = tensor.extract(b, lengths[i], [t])
            row = tensor.extract(b, ids[i], [t, k])
            live = a.cmpi(b, a.ICmp.SLT, a.cast(b, k, int32), length)
            valid = a.cmpi(b, a.ICmp.ULT, row, caches[i][1][0] * page)
            values.append(a.select(b, a.andi(b, live, valid), row, a.const(b, -1, int32), int32))
        return a.select(b, window, *values, int32)

    slots = em.map([6, p.tiles, 64], slot, torch.int32)
    valid = em.map(slots[1], lambda b, x, _: a.cmpi(b, a.ICmp.SGE, x, 0), torch.bool,
                   inputs=(slots,), maps=(identity_map(3),))

    def decode(b, _):
        t, tile, lane, col = _coordinates(b, 4)
        row = tensor.extract(b, em.typed(slots), [t, tile, lane])
        live = a.cmpi(b, a.ICmp.SGE, row, 0)
        window = a.cmpi(b, a.ICmp.ULT, tile, 2)
        tail = a.cmpi(b, a.ICmp.UGE, col, 448)
        j = a.remui(b, col, 448)
        rope = a.addi(b, a.muli(b, a.remui(b, col, 64), 2), 448)
        values = []
        for cache, size in zip(caches, p.layout[:2], strict=True):
            # Bound speculative extracts from the unselected plane.
            r = a.remui(b, a.cast(b, row, index), cache[1][0] * size)
            page, token = a.divui(b, r, size), a.remui(b, r, size)

            def byte(offset):
                return tensor.extract(b, em.typed(cache), [page, offset])

            base = a.muli(b, token, 576)
            code = a.bitcast(b, byte(a.addi(b, base, j)), int8, float8_e4m3fn)
            scales = a.addi(b, a.muli(b, token, 8), size * 576)
            e = a.cast(b, byte(a.addi(b, scales, a.divui(b, j, 64))), int32)
            bits = a.maxui(b, a.shli(b, e, 23), 0x400000)
            x = a.mulf(b, a.extf(b, code, float8_e4m3fn, float32), a.bitcast(b, bits, int32, float32))
            addr = a.addi(b, base, rope)
            halves = a.ori(b, a.cast(b, byte(addr), int16),
                           a.shli(b, a.cast(b, byte(a.addi(b, addr, 1)), int16), 8))
            values.append(a.select(b, tail, a.bitcast(b, halves, int16, bfloat16),
                                   a.truncf(b, x, float32, bfloat16), bfloat16))
        return a.select(b, live, a.select(b, window, *values, bfloat16), a.const(b, 0., bfloat16), bfloat16)

    return em.map([6, p.tiles, 64, 512], decode, torch.bfloat16), valid


def _attention(em, q, kv, valid, p):
    shape = [6, p.tiles, 16, 64]
    dot = contract(em, q, kv, shape, ((0, 2, 4), (0, 1, 3, 4)))
    neg = NEG_INF[torch.float32]

    def mask(b, x, live, _):
        scaled = a.mulf(b, x, a.const(b, float_literal(p.scale)))
        return a.select(b, live, scaled, a.const(b, neg))

    scores = em.map(shape, mask, inputs=(dot, valid),
                    maps=(identity_map(4), affine_map(4, [dim(i) for i in (0, 1, 3)])))

    def replace_empty(b, x):
        empty = a.cmpf(b, a.FCmp.OEQ, x, a.const(b, neg))
        return a.select(b, empty, a.const(b, 0.), x)

    mx = pointwise(em, replace_empty, reduction(em, a.maximumf, scores, [3]))

    def probability(b, x, m, _):
        exponent = a.mulf(b, a.subf(b, x, m), a.const(b, "0x3FB8AA3B"))
        return Value(math.exp2(b, exponent), float32)

    prob = em.map(shape, probability, inputs=(scores, mx),
                  maps=(identity_map(4), affine_map(4, [dim(i) for i in range(3)])))
    total = reduction(em, a.addf, prob, [3])
    high = pointwise(em, lambda b, x: x, prob, dtype=torch.bfloat16)

    def residual(b, x, h):
        return a.subf(b, x, h)

    low = pointwise(em, residual, prob, high, dtype=torch.bfloat16)
    axes = ((0, 1, 2, 4), (0, 1, 4, 3))
    part = contract(em, high, kv, [6, p.tiles, 16, 512], axes)
    return contract(em, low, kv, part[1], axes, part[0]), mx, total


def _publish(em, mode, outputs, previous, sync, el, pos):
    def late(b, t):
        length = tensor.extract(b, el, [t])
        position = tensor.extract(b, pos, [t])
        start = a.subi(b, a.addi(b, position, 1), a.muli(b, a.extsi(b, length, int32, int64), 128))
        return a.cmpi(b, a.ICmp.SLE, start, a.cast(b, t, int64)), length

    def update(b, new, old, _):
        t, tile = _coordinates(b, 2)
        pending, length = late(b, t)
        last = a.addi(b, a.divui(b, a.subi(b, a.maxsi(b, length, 1), 1), 64), 2)
        skip = a.andi(b, pending, a.cmpi(b, a.ICmp.EQ, a.cast(b, tile, int32), last))
        return a.select(b, skip, new, old) if mode == 2 else a.select(b, skip, old, new)

    result = []
    for i, pair in enumerate(outputs):
        shape = pair[1]
        old = previous[i] if mode == 2 else (em.empty(shape, torch.float32), shape)
        result.append(em.map(shape, update, inputs=(pair, old), maps=[identity_map(len(shape))] * 2))

    if mode == 2:
        def signal(b, _):
            word = linalg.index(b, 0)
            t = a.remui(b, a.subi(b, word, 8), 6)
            pending, _ = late(b, t)
            flag = a.andi(b, pending, a.cmpi(b, a.ICmp.UGE, word, 8))
            lo, hi = [tensor.extract(b, sync, [a.const(b, k, index)]) for k in (2, 3)]
            epoch = a.ori(b, a.shrui(b, lo, 20), a.shli(b, hi, 12))
            return a.select(b, flag, a.addi(b, epoch, 1), tensor.extract(b, sync, [word]), int32)

        result.append(em.map([14], signal, torch.int32))
    return result


def import_partial(p, mode, frequencies, *, regions):
    """Model the 14-word sync prefix and tile-2 destinations as functional updates."""
    if type(mode) is not int or mode not in (0, 1, 2):
        raise ValueError("invalid HCA partial mode")
    em = Rows("hca_partial", 6)
    caches = [em.operand([n, s], torch.uint8) for n, s in
              ((p.window_pages, p.window_stride), (p.extra_pages, p.extra_stride))]
    ids = [em.typed(em.operand([6, n], torch.int32)) for n in (128, p.layout[2])]
    lengths = [em.typed(em.operand([6], torch.int32)) for _ in range(2)]
    q = em.operand([6, 16, 512], torch.bfloat16)
    freq = em.typed(em.operand([frequencies, 64]))
    pos = em.typed(em.operand([6], torch.int64))
    previous, sync = [], None
    if mode == 2:
        previous = [em.operand(shape) for shape in ([6, p.tiles, 16, 512], [6, p.tiles, 16], [6, p.tiles, 16])]
        sync = em.typed(em.operand([14], torch.int32))
    start = len(em.lines)
    kv, valid = _cache(em, caches, ids, lengths, p)
    outputs = _attention(em, _query(em, q, freq, pos), kv, valid, p)
    if mode:
        outputs = _publish(em, mode, outputs, previous, sync, lengths[1], pos)
    if regions:
        outputs = em.region(start, "_result", *outputs)
    for pair in outputs:
        arg = em.fresh("out"), memref_type(pair[1], em.dtype_of(pair[0]))
        em.args.append(arg)
        bufferization.materialize_in_destination(em, em.typed(pair), arg)
    return em.module(em.kind, em.args)
