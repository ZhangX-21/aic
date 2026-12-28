"""Grouped WoA with logical SfAtom reads and one final BF16 rounding."""
import torch

from aic.core.dialects import arith as a, bufferization, linalg, math, tensor
from aic.core.dialects.affine_map import affine_map, dim, identity_map
from aic.core.dtypes import float32, float8_e4m3fn, int8
from aic.core.ir.builder import Value
from ..common import Rows, memref_type, tensor_type
from ..compute import pointwise


def _decode(em, data, scales):
    groups, rows, width = data[1]
    # Physical byte order [row//128, k//128, row%32, row//32%4, k//32%4].
    size = (groups * rows + 127) // 128 * 128 * (width // 32)
    flat = tensor_type([size], torch.uint8)
    packed = tensor.reshape(em, em.typed(scales), [range(len(scales[1]))], flat)

    def read(b, code, _):
        g, i, k = (linalg.index(b, axis) for axis in range(3))
        row = a.addi(b, a.muli(b, g, rows), i)
        tile = a.addi(b, a.muli(b, a.divui(b, row, 128), width // 128), a.divui(b, k, 128))
        lane = a.addi(b, a.muli(b, a.remui(b, row, 32), 4), a.remui(b, a.divui(b, row, 32), 4))
        byte = a.addi(b, a.muli(b, lane, 4), a.remui(b, a.divui(b, k, 32), 4))
        offset = a.addi(b, a.muli(b, tile, 512), byte)
        e = tensor.extract(b, (packed, flat), [offset])
        exponent = a.subf(b, a.uitofp(b, e, int8, float32), a.const(b, 127.))
        invalid = a.cmpi(b, a.ICmp.EQ, e, a.const(b, 255, int8))
        scale = a.select(b, invalid, a.const(b, "0x7FC00000"), math.exp2(b, exponent))
        return a.mulf(b, a.extf(b, code, float8_e4m3fn, float32), scale)

    return em.map(data[1], read, inputs=[data], maps=[identity_map(3)])


def import_woa(p, *, regions):
    # Activation scales occupy a single 128-row atom. Weight scales have
    # no row padding. Both layouts store complete 128-wide tiles.
    if (any(type(v) is not int or v <= 0 for v in (p.groups, p.tokens, p.n, p.k, p.stride))
            or p.groups * p.tokens > 128 or p.groups * p.n % 128 or p.k % 128 or p.stride < p.k):
        raise ValueError("invalid WoA scale layout or activation stride")
    em = Rows("hca_woa", p.tokens)
    shape = [p.groups, p.tokens, p.k]
    fp8 = torch.float8_e4m3fn
    arg = em.fresh("in"), memref_type(shape, fp8, [p.tokens * p.stride, p.stride, 1])
    em.args.append(arg)
    x = em.input_tensor(arg, shape, fp8), shape
    sf = em.operand([128, p.k // 32], torch.uint8)
    w = em.operand([p.groups, p.n, p.k], fp8)
    ws = em.operand([p.groups, p.n, p.k // 32], torch.uint8)
    start = len(em.lines)
    pair = grouped_projection(em, p, x, sf, w, ws)
    if regions:
        pair, = em.region(start, "_result", pair)
    dst = em.fresh("out"), memref_type(pair[1], torch.bfloat16)
    em.args.append(dst)
    bufferization.materialize_in_destination(em, em.typed(pair), dst)
    return em.module(em.kind, em.args)


def grouped_projection(em, p, x, sf, w, ws):
    lhs, rhs = _decode(em, x, sf), _decode(em, w, ws)
    shape = [p.tokens, p.groups, p.n]
    init = linalg.fill(em, a.const(em, 0.), (em.empty(shape, torch.float32), tensor_type(shape)))
    maps = [affine_map(4, [dim(i) for i in axes]) for axes in ((1, 0, 3), (1, 2, 3), (0, 1, 2))]

    def accumulate(b, x, w, total):
        return Value(math.fma(b, x, w, total), float32)

    acc = linalg.generic(em, [em.typed(lhs), em.typed(rhs)], [(init, tensor_type(shape))],
                         maps, linalg.iterator_types(4, (3,)), accumulate)
    rounded = pointwise(em, lambda b, x: x, (acc, shape), dtype=torch.bfloat16)
    out = [p.tokens, p.groups * p.n]
    value = tensor.reshape(em, em.typed(rounded), [[0], [1, 2]], tensor_type(out, torch.bfloat16))
    em.dt[value] = torch.bfloat16
    return value, out
