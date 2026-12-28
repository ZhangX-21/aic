"""HCA inverse rotation, head contraction and padded MXFP8 output planes."""
import torch

from aic.core.dialects import arith as a, bufferization, linalg, math, tensor
from aic.core.dialects.affine_map import affine_map, dim, identity_map
from aic.core.dtypes import bfloat16, float32, float8_e4m3fn, index, int8
from aic.core.ir.builder import Value
from ..common import Rows, memref_type, tensor_type
from ..compute import pointwise


def _mix(em, x, weight, table, positions):
    def rotate(b, value, pos, _):
        t, h, j = (linalg.index(b, i) for i in range(3))
        row = a.cast(b, pos, index)
        offset = a.remui(b, j, 64)
        even = a.muli(b, a.divui(b, offset, 2), 2)
        c = tensor.extract(b, em.typed(table), [row, even])
        s = tensor.extract(b, em.typed(table), [row, a.addi(b, even, 1)])
        mate = tensor.extract(b, em.typed(x), [t, h, a.xori(b, j, 1)])
        # HALOps rounds both products separately before the inverse rotation.
        def ftz(x):
            tiny = a.cmpf(b, a.FCmp.OLT, math.absf(b, x), a.const(b, "0x00800000"))
            return a.select(b, tiny, math.copysign(b, a.const(b, 0.), x), x)

        direct = ftz(a.mulf(b, ftz(a.extf(b, value, bfloat16, float32)), ftz(c)))
        cross = ftz(a.mulf(b, ftz(a.extf(b, mate, bfloat16, float32)), ftz(s)))
        y = ftz(a.select(b, a.cmpi(b, a.ICmp.EQ, offset, even),
                         a.addf(b, direct, cross), a.subf(b, direct, cross)))
        return a.select(b, a.cmpi(b, a.ICmp.ULT, j, 448), value,
                        a.truncf(b, y, float32, bfloat16), bfloat16)

    rotated = em.map(x[1], rotate, torch.bfloat16, (x, positions),
                     (identity_map(3), affine_map(3, [dim(0)])))
    shape = [em.rows, 64, 16, 32]
    tiles = tensor.reshape(em, em.typed(rotated), [[0], [1], [2, 3]],
                           tensor_type(shape, torch.bfloat16), output_shape=shape)

    def accumulate(b, w, v, total):
        return Value(math.fma(b, a.extf(b, w, bfloat16, float32),
                              a.extf(b, v, bfloat16, float32), total), float32)

    init = linalg.fill(em, a.const(em, 0.), (em.empty(shape, torch.float32), tensor_type(shape)))
    maps = [affine_map(5, [dim(i) for i in axes]) for axes in ((1, 4), (0, 4, 2, 3), (0, 1, 2, 3))]
    mixed = linalg.generic(em, [em.typed(weight), (tiles, tensor_type(shape, torch.bfloat16))],
                           [(init, tensor_type(shape))], maps, linalg.iterator_types(5, (4,)), accumulate)
    return pointwise(em, lambda b, x: x, (mixed, shape), dtype=torch.bfloat16)


def _quantize(em, values):
    shape = values[1][:-1]
    init = linalg.fill(em, a.const(em, 0.), (em.empty(shape, torch.float32), tensor_type(shape)))

    def maximum(b, x, acc):
        return a.maxnumf(b, acc, math.absf(b, a.extf(b, x, bfloat16, float32)))

    groups = affine_map(4, [dim(i) for i in range(3)])
    maxima = linalg.generic(em, [em.typed(values)], [(init, tensor_type(shape))],
                            [identity_map(4), groups], linalg.iterator_types(4, (3,)), maximum)

    def exponent(b, peak, _):
        peak = a.maxnumf(b, peak, a.const(b, "0x2EDBE6FF"))
        power = math.ceil(b, math.log2(b, a.divf(b, peak, a.const(b, 448.))))
        # HALOps fast math takes the next exponent on exact negative
        # powers of two after division by 448. Model that tie explicitly.
        boundary = a.mulf(b, math.exp2(b, power), a.const(b, 448.))
        tie = a.andi(b, a.cmpf(b, a.FCmp.OEQ, peak, boundary),
                     a.cmpf(b, a.FCmp.OLT, peak, a.const(b, 448.)))
        biased = a.addf(b, power, a.select(b, tie, a.const(b, 128.), a.const(b, 127.)))
        bounded = a.minnumf(b, a.maxnumf(b, biased, a.const(b, 0.)), a.const(b, 254.))
        return a.fptoui(b, bounded, float32, int8)

    scales = em.map(shape, exponent, torch.uint8, [(maxima, shape)], [identity_map(3)])

    def encode(b, x, e, _):
        inverse = math.exp2(b, a.subf(b, a.const(b, 127.), a.uitofp(b, e, int8, float32)))
        scaled = a.mulf(b, x, a.truncf(b, inverse, float32, bfloat16), bfloat16)
        v = a.maxnumf(b, a.extf(b, scaled, bfloat16, float32), a.const(b, -448.))
        return a.truncf(b, a.minnumf(b, v, a.const(b, 448.)), float32, float8_e4m3fn)

    codes = em.map(values[1], encode, torch.float8_e4m3fn, (values, scales), (identity_map(4), groups))
    return codes, scales


def _pack(em, p, codes, scales):
    heads = 64 // p.groups
    rows = p.groups * p.tokens
    blocks = heads * 16
    leading = [p.groups, p.tokens] if p.group_major else [p.tokens, p.groups]

    def code(b, _):
        first, second, col = (linalg.index(b, i) for i in range(3))
        g, t = (first, second) if p.group_major else (second, first)
        h = a.addi(b, a.muli(b, g, heads), a.divui(b, col, 512))
        k = a.remui(b, a.divui(b, col, 32), 16)
        return tensor.extract(b, em.typed(codes), [t, h, k, a.remui(b, col, 32)])

    def scale(b, _):
        # Invert the 128-row x 4-byte SfAtom permutation at each physical byte.
        addr = a.addi(b, a.muli(b, linalg.index(b, 0), blocks), linalg.index(b, 1))
        atom = a.divui(b, addr, 512)
        base = a.muli(b, a.divui(b, atom, blocks // 4), 128)
        lane = a.remui(b, a.divui(b, addr, 16), 32)
        band = a.remui(b, a.divui(b, addr, 4), 4)
        row = a.addi(b, base, a.addi(b, lane, a.muli(b, band, 32)))
        k = a.addi(b, a.muli(b, a.remui(b, atom, blocks // 4), 4), a.remui(b, addr, 4))
        safe = a.remui(b, row, rows)
        first, second = a.divui(b, safe, leading[1]), a.remui(b, safe, leading[1])
        g, t = (first, second) if p.group_major else (second, first)
        h = a.addi(b, a.muli(b, g, heads), a.divui(b, k, 16))
        e = tensor.extract(b, em.typed(scales), [t, h, a.remui(b, k, 16)])
        return a.select(b, a.cmpi(b, a.ICmp.ULT, row, rows), e, a.const(b, 0, int8), int8)

    return (em.map([*leading, heads * 512], code, torch.float8_e4m3fn),
            em.map([(rows + 127) // 128 * 128, blocks], scale, torch.uint8))


def import_postmix(p, frequencies, *, regions):
    em = Rows("hca_postmix", p.tokens)
    x = em.operand([p.tokens, 64, 512], torch.bfloat16)
    weight = em.operand([64, 64], torch.bfloat16)
    table = em.operand([frequencies, 64])
    pos = em.operand([p.tokens], torch.int64)
    start = len(em.lines)
    mixed = _mix(em, x, weight, table, pos)
    outputs = _pack(em, p, *_quantize(em, mixed))
    if regions:
        outputs = em.region(start, "_result", *outputs)
    for pair in outputs:
        arg = em.fresh("out"), memref_type(pair[1], em.dtype_of(pair[0]))
        em.args.append(arg)
        bufferization.materialize_in_destination(em, em.typed(pair), arg)
    return em.module(em.kind, em.args)
