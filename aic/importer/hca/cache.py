"""Logical HCA rows. Lowering binds indirect views and masked destination rows.

The two C128 source views address the buffered and ragged portions of each
window. Only the selected portion is valid. Cache outputs are separate data,
scale and rotary planes of the same destination row. No dense temporary is
allocated by the module implementation.
"""
import torch

from aic.core.dialects import arith, linalg, math, tensor
from aic.core.dialects.affine_map import affine_map, dim, identity_map
from aic.core.dtypes import bfloat16, float8_e4m3fn, float32, index, int8, int32
from ..common import Rows, finite_fp32, float_literal, tensor_type
from ..compute import pointwise, reduction
from ..norm import _sum_squares
from ..projection import projection


def compression(rows):
    em = Rows("hca_compress", rows)
    src = [em.typed(em.operand([rows, 128, 1024])) for _ in range(2)]
    plan = em.operand([rows, 4], torch.int32)
    bias = em.operand([128, 512])
    start = len(em.lines)

    def window(b, _):
        t, j, k = [linalg.index(b, i) for i in range(3)]
        word = tensor.extract(b, em.typed(plan), [t, arith.const(b, 1, index)])
        count = arith.shrui(b, word, 16)
        prefix = arith.cmpi(b, arith.ICmp.ULT, j, arith.index_cast(b, count, int32, index))
        # These logical windows are padded. Lowering selects the address
        # before the load so neither padding nor a gather is materialized.
        return arith.select(b, prefix, *(tensor.extract(b, x, [t, j, k]) for x in src))

    data = em.map([rows, 128, 1024], window)
    data, = em.region(start, "_input", data)
    start = len(em.lines)

    def half(offset):
        def read(b, _):
            t, j, k = [linalg.index(b, i) for i in range(3)]
            return tensor.extract(b, em.typed(data), [t, j, arith.addi(b, k, offset)])
        return em.map([rows, 128, 512], read)

    values = half(0)
    scores = pointwise(em, arith.addf, half(512), bias)
    peak = reduction(em, arith.maximumf, scores, [1], keepdim=True)
    weights = pointwise(em, lambda b, s, p: math.exp(b, arith.subf(b, s, p)), scores, peak)
    total = reduction(em, arith.addf, weights, [1])
    weighted = reduction(em, arith.addf, pointwise(em, arith.mulf, weights, values), [1])
    return em.finish(start, pointwise(em, arith.divf, weighted, total), _active(em, plan))


def _active(em, plan):
    def valid(b, _):
        indices = [linalg.index(b, 0), arith.const(b, 0, index)]
        return arith.cmpi(b, arith.ICmp.NE, tensor.extract(b, em.typed(plan), indices), -1)

    return em.map([em.rows], valid, torch.bool)


def write_rows(rows):
    em = Rows("hca_write", rows)
    # The source view is indexed by plan[:, 0]. A negative destination
    # denotes a suppressed store, so the old state remains untouched.
    source = em.operand([rows, 1024])
    plan = em.operand([rows, 2], torch.int32)
    start = len(em.lines)
    valid, = em.region(start, "_input", _active(em, plan))
    start = len(em.lines)

    def destination(b, ok, _):
        indices = [linalg.index(b, 0), arith.const(b, 1, index)]
        slot = tensor.extract(b, em.typed(plan), indices)
        return arith.select(b, ok, slot, arith.const(b, -1, int32), int32)

    slot = em.map([rows], destination, torch.int32, [valid], [identity_map(1)])
    data = em.map([rows, 1024], lambda b, x, ok, _: arith.select(b, ok, x, arith.const(b, 0.)),
                  inputs=[source, valid], maps=[identity_map(2), affine_map(2, [dim(0)])])
    return em.finish(start, data, slot)


def _norm(em, x, weight, eps, rounded):
    total = _sum_squares(em, x, [-1])

    def inverse(b, v):
        mean = arith.divf(b, v, arith.const(b, float(x[1][-1])))
        return math.rsqrt(b, arith.addf(b, mean, arith.const(b, float_literal(eps))))

    inv = pointwise(em, inverse, total)
    return pointwise(em, lambda b, a, s, w: arith.mulf(b, arith.mulf(b, a, s), w),
                     x, inv, weight, dtype=torch.bfloat16 if rounded else torch.float32)


def _quant(em, x, group):
    rows, width = x[1]
    groups = [rows, width // group]
    tiled = groups + [group]
    magnitude = pointwise(em, math.absf, x)
    split = tensor.reshape(em, em.typed(magnitude), [[0], [1, 2]], tensor_type(tiled), output_shape=tiled)
    peaks = reduction(em, arith.maximumf, (split, tiled), [-1])

    def exponent(b, peak):
        if group == 32:
            v = arith.maxnumf(b, peak, arith.const(b, float_literal(1e-10)))
            ratio = arith.mulf(b, v, arith.const(b, float_literal(1 / 448)))
            e = arith.addf(b, math.ceil(b, math.log2(b, ratio)), arith.const(b, 127.))
            return arith.minnumf(b, arith.maxnumf(b, e, arith.const(b, 0.)), arith.const(b, 254.))
        v = arith.maxnumf(b, peak, arith.const(b, float_literal(1e-4)))
        ratio = arith.divf(b, v, arith.const(b, 448.))
        bits = arith.addi(b, arith.bitcast(b, ratio, float32, int32), 0x7fffff)
        return arith.uitofp(b, arith.shrui(b, bits, 23), int32, float32)

    scale = pointwise(em, exponent, peaks)

    def encode(b, v, _):
        e = tensor.extract(b, em.typed(scale), [linalg.index(b, 0), arith.divui(b, linalg.index(b, 1), group)])
        if v.ty == bfloat16:
            v = arith.extf(b, v, bfloat16, float32)
        y = arith.mulf(b, v, math.exp2(b, arith.subf(b, arith.const(b, 127.), e)))
        y = arith.maxnumf(b, arith.minnumf(b, y, arith.const(b, 448.)), arith.const(b, -448.))
        return arith.truncf(b, y, float32, float8_e4m3fn)

    codes = em.map(x[1], encode, torch.float8_e4m3fn, [x], [identity_map(2)])
    sf = em.map(groups, lambda b, e, _: arith.trunci(b, arith.fptoui(b, e, float32, int32), int32, int8),
                torch.uint8, [scale], [identity_map(2)])
    return codes, sf


def _rotate(em, key, angles, compressed):
    def rotate(b, _):
        t, j = linalg.index(b, 0), linalg.index(b, 1)
        even = arith.muli(b, arith.divui(b, j, 2), 2)
        col = arith.addi(b, even, 448)
        x = tensor.extract(b, em.typed(key), [t, col])
        y = tensor.extract(b, em.typed(key), [t, arith.addi(b, col, 1)])
        c = tensor.extract(b, em.typed(angles), [t, even])
        s = tensor.extract(b, em.typed(angles), [t, arith.addi(b, even, 1)])
        ys = arith.mulf(b, y, s)
        re = arith.subf(b, arith.mulf(b, x, c), ys) if compressed else math.fma(b, x, c, arith.negf(b, ys))
        im = math.fma(b, x, s, arith.mulf(b, y, c))
        return arith.truncf(b, arith.select(b, arith.cmpi(b, arith.ICmp.EQ, j, even), re, im), float32, bfloat16)

    return em.map([em.rows, 64], rotate, torch.bfloat16)


def cache_rows(kind, rows, stride, q_eps, kv_eps):
    em = Rows(kind, rows)
    em.constants = {"q_eps": repr(float(q_eps)), "kv_eps": repr(float(kv_eps))}
    compressed = kind == "hca_store"
    up = kind == "hca_qnorm"
    dt = torch.float32 if compressed else torch.bfloat16
    x = em.operand([rows, 512 if compressed else 1536], dt, stride)
    if not compressed:
        qw = em.operand([1024], dt)
    kw = em.operand([512], dt)
    # Lowering indexes angles by position (plan.start - 128 for C128)
    # and compressed locations by the low 16 bits of plan[:, 1].
    angles = em.operand([rows, 64])
    if compressed:
        plan = em.operand([rows, 4], torch.int32)
    loc = em.operand([rows], torch.int64 if compressed else torch.int32)
    if up:
        w = em.operand([8192, 1024], torch.float8_e4m3fn)
        sw = em.operand([8192, 32], torch.uint8)
    start = len(em.lines)
    key = _norm(em, x if compressed else em.columns(x, 1024, 512), kw, kv_eps, False)
    query = [] if compressed else [_norm(em, em.columns(x, 0, 1024), qw, q_eps, True)]
    key, *query = em.region(start, "_input", key, *query)
    start = len(em.lines)
    prefix = em.columns(key, 0, 448)
    if compressed:
        prefix = pointwise(em, lambda b, x: x, prefix, dtype=torch.bfloat16)
    cache = [*_quant(em, prefix, 64), _rotate(em, key, angles, compressed)]
    if compressed:
        valid = _active(em, plan)
    else:
        valid = em.map([rows], lambda b, v, _: arith.cmpi(b, arith.ICmp.SGE, v, 0),
                       torch.bool, [loc], [identity_map(1)])

    def destination(b, slot, ok, _):
        return arith.select(b, ok, slot, arith.const(b, -1, slot.ty), slot.ty)

    cache.append(em.map([rows], destination, em.dtype_of(loc[0]), [loc, valid], [identity_map(1)] * 2))
    outputs = [] if compressed else list(_quant(em, query[0], 32))
    if up:
        q, sf = outputs
        out = projection(em, em.typed(q), em.typed(w), rows, w[1][0], q[1][1],
                         sx=em.typed(sf), sw=em.typed(sw))
        outputs.insert(0, out)
    return em.finish(start, *outputs, *cache)


def import_rows(kind, rows, stride=512, q_eps=0., kv_eps=0.):
    if type(rows) is not int or rows <= 0:
        raise ValueError("invalid row count")
    if kind == "hca_compress":
        return compression(rows)
    if kind == "hca_write":
        return write_rows(rows)
    if kind not in ("hca_qkv", "hca_qnorm", "hca_store"):
        raise ValueError("invalid HCA row computation")
    if not all(finite_fp32(e) for e in (q_eps, kv_eps)):
        raise ValueError("expected finite FP32 epsilon")
    return cache_rows(kind, rows, stride, q_eps, kv_eps)
