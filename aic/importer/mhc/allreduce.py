"""Local mHC computation. The first operand is the completed peer sum."""

import torch

from aic.core.dialects import arith as a, bufferization, linalg, math, tensor
from aic.core.dialects.affine_map import affine_map, constant, dim, identity_map
from aic.core.dtypes import bfloat16, float32
from aic.core.ir.builder import Value
from aic.problems.mhc.ar import HIDDEN, MIX
from ..common import Rows, float_literal, memref_type, tensor_type
from ..quant import quantize_mx
from .compute import mix_streams, mx_exponent, sigmoid, weighted_sum


def _normalize(em, matrix, repeat, eps):
    shape = matrix[1]
    t, i, j = map(dim, range(3))

    def across(value, row, body):
        maps = [identity_map(3)] + [
            affine_map(3, [t, i, constant(k)] if row else [t, constant(k), j]) for k in range(4)
        ]
        return em.map(shape, body, inputs=[value] * 5, maps=maps)

    def exponent(b, x, u, v, w, z, _):
        peak = a.maxnumf(b, a.maxnumf(b, u, v), a.maxnumf(b, w, z))
        delta = a.subf(b, x, peak)
        return Value(math.exp2(b, a.mulf(b, delta, a.const(b, "0x3FB8AA3B"))), float32)

    def normalize(b, x, u, v, w, z, _):
        total = a.addf(b, a.addf(b, u, w), a.addf(b, v, z))
        bias = a.const(b, float_literal(eps))
        inv = a.divf(b, a.const(b, 1.0), total if initial else a.addf(b, total, bias))
        return Value(math.fma(b, x, inv, bias), float32) if initial else a.mulf(b, x, inv)

    result = across(matrix, True, exponent)
    for step in range(2 * repeat):
        initial = step == 0
        result = across(result, step % 2 == 0, normalize)
    return result


def _products(em, mixed, fn):
    m, _, h = mixed[1]
    shape = [MIX, 4, h]
    matrix = tensor.reshape(em, em.typed(fn), [[0], [1, 2]], tensor_type(shape), output_shape=shape)
    em.dt[matrix] = torch.float32
    t, i, j, k = map(dim, range(4))

    def reduce(shape, rhs, axes, gram):
        def dot(b, x, y, acc):
            u = a.extf(b, x, bfloat16, float32)
            v = a.extf(b, y, bfloat16, float32) if gram else y
            return Value(math.fma(b, v, u, acc), float32)

        ty = tensor_type(shape)
        init = linalg.fill(em, a.const(em, 0.0), (em.empty(shape, torch.float32), ty))
        out = linalg.generic(
            em,
            [em.typed(mixed), em.typed(rhs)],
            [(init, ty)],
            [affine_map(4, dims) for dims in axes],
            linalg.iterator_types(4, tuple(range(len(shape), 4))),
            dot,
        )
        em.dt[out] = torch.float32
        return out, shape

    gram = reduce([m, 4, 4], mixed, [[t, i, k], [t, j, k], [t, i, j]], True)
    dots = reduce([m, MIX], (matrix, shape), [[t, j, k], [i, j, k], [t, i]], False)
    return gram, dots


def import_mhc_ar(problem, scalars, *, regions):
    rms, pre, sk, mult, repeat, norm = scalars
    m, h = problem.tokens, HIDDEN
    em = Rows("mhc_ar", m)
    x = em.operand([m, h], torch.bfloat16)
    residual = em.operand([m, 4, h], torch.bfloat16)
    post, comb = em.operand([m, 4]), em.operand([m, 4, 4])
    fn, scale, base = em.operand([MIX, 4 * h]), em.operand([3]), em.operand([MIX])
    weight = em.operand([h], torch.bfloat16)
    start = len(em.lines)
    t, i, j = map(dim, range(3))
    c = list(map(constant, range(4)))
    if problem.comb_logits:
        comb = _normalize(em, comb, repeat, sk)

    def mix(b, v, s, *args):
        rows = [a.extf(b, r, bfloat16, float32) for r in args[:4]]
        return mix_streams(b, a.extf(b, v, bfloat16, float32), s, rows, args[4:8])

    axes = [[t, j], [t, i]] + [[t, k, j] for k in c] + [[t, k, i] for k in c]
    mixed = em.map(
        [m, 4, h],
        mix,
        torch.bfloat16,
        [x, post] + [residual] * 4 + [comb] * 4,
        [affine_map(3, dims) for dims in axes],
    )
    gram, dots = _products(em, mixed, fn)

    def inverse(b, u, v, w, z, _):
        total = a.addf(b, a.addf(b, u, v), a.addf(b, w, z))
        mean = a.mulf(b, total, a.const(b, float_literal(1 / (4 * h))))
        return a.divf(b, a.const(b, 1.0), a.addf(b, math.sqrt(b, mean), a.const(b, float_literal(rms))))

    inv = em.map([m], inverse, inputs=[gram] * 4, maps=[affine_map(1, [t, k, k]) for k in c])

    def section(pair, offset, size):
        shape = pair[1][:-1] + [size]
        v = tensor.extract_slice(em, em.typed(pair), [0] * (len(shape) - 1) + [offset], shape, tensor_type(shape))
        em.dt[v] = torch.float32
        return v, shape

    def project(index, width):
        def gate(b, dot, factor, s, bias, _):
            z = Value(math.fma(b, a.mulf(b, factor, dot), s, bias), float32)
            if index == 2:
                return z
            g = sigmoid(b, z, a.const(b, 1.0))
            return (
                a.addf(b, g, a.const(b, float_literal(pre)))
                if not index
                else a.mulf(b, g, a.const(b, float_literal(mult)))
            )

        return em.map(
            [m, width],
            gate,
            inputs=[section(dots, index * 4, width), inv, scale, section(base, index * 4, width)],
            maps=[identity_map(2), affine_map(2, [t]), affine_map(2, [c[index]]), affine_map(2, [i])],
        )

    gates, post_out, logits = project(0, 4), project(1, 4), project(2, 16)
    shape = [m, 4, 4]
    cm = tensor.reshape(em, em.typed(logits), [[0], [1, 2]], tensor_type(shape), output_shape=shape)
    em.dt[cm] = torch.float32
    comb_out = (
        em.map(shape, lambda b, v, _: v, inputs=[(cm, shape)], maps=[identity_map(3)])
        if problem.return_logits
        else _normalize(em, (cm, shape), repeat, sk)
    )

    def variance(b, *args):
        ss = a.const(b, 0.0)
        for u in range(4):
            for v in range(4):
                ss = Value(math.fma(b, a.mulf(b, args[u], args[4 + 4 * u + v]), args[v], ss), float32)
        mean = a.mulf(b, ss, a.const(b, float_literal(1 / h)))
        return Value(math.rsqrt(b, a.addf(b, mean, a.const(b, float_literal(norm)))), float32)

    upper = [[t, c[min(u, v)], c[max(u, v)]] for u in range(4) for v in range(4)]
    rn = em.map(
        [m],
        variance,
        inputs=[gates] * 4 + [gram] * 16,
        maps=[affine_map(1, axes) for axes in [[t, k] for k in c] + upper],
    )

    def output(b, *args):
        rows = [a.extf(b, r, bfloat16, float32) for r in args[4:8]]
        y = weighted_sum(b, args[:4], rows)
        value = a.mulf(b, a.extf(b, y, bfloat16, float32), args[8])
        return a.truncf(b, a.mulf(b, value, a.extf(b, args[9], bfloat16, float32)), float32, bfloat16)

    axes = [[t, k] for k in c] + [[t, k, i] for k in c] + [[t], [i]]
    layer = em.map(
        [m, h],
        output,
        torch.bfloat16,
        [gates] * 4 + [mixed] * 4 + [rn, weight],
        [affine_map(2, dims) for dims in axes],
    )
    outputs = [mixed, layer, post_out, comb_out, *quantize_mx(em, layer, ignore_nan=True, exponent_fn=mx_exponent)]
    if regions:
        outputs = em.region(start, "_result", *outputs)
    for pair in outputs:
        arg = em.fresh("out"), memref_type(pair[1], em.dtype_of(pair[0]))
        em.args.append(arg)
        bufferization.materialize_in_destination(em, em.typed(pair), arg)
    return em.module(em.kind, em.args)
