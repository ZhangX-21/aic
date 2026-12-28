"""Four-stream tail with HALOps post rounding and outside-sqrt head epsilon."""
import torch

from aic.core.dialects import arith as a, bufferization, math
from aic.core.dialects.affine_map import affine_map, constant, dim, identity_map
from aic.core.dtypes import bfloat16, float32
from aic.core.ir.builder import Value
from aic.core.errors import LinalgUnsupported
from aic.problems.mhc.tail import tail_inputs

from ..common import Rows, finite_fp32, float_literal, memref_type
from ..compute import pointwise, reduction
from .mix import _head_reductions


def import_tail(p, *, regions):
    m, h = p.M, p.H
    if (p.mhc or not p.with_post or type(p.aux) is not bool
            or any(type(d) is not int or d <= 0 for d in (m, h))
            or not all(finite_fp32(v) for v in (p.norm_eps, p.hc_eps, p.rms_eps))):
        raise LinalgUnsupported("expected a complete HALOps tail with finite epsilon values")
    em = Rows("hc_tail", m)
    em.constants.update(norm_eps=str(float(p.norm_eps)), hc_eps=str(float(p.hc_eps)),
                        rms_eps=str(float(p.rms_eps)), eps_outside_sqrt="true")
    types = {bfloat16: torch.bfloat16, float32: torch.float32}
    x, residual, post, comb, fn, scale, base, weight = (
        em.operand(list(shape), types[dtype]) for shape, dtype in tail_inputs(m, h)
    )
    start = len(em.lines)
    t, o, j = dim(0), dim(1), dim(2)

    def mix(b, v, s, *args):
        acc = a.mulf(b, s, a.extf(b, v, bfloat16, float32))
        for i in range(4):
            r = a.extf(b, args[i], bfloat16, float32)
            acc = Value(math.fma(b, args[4+i], r, acc), float32)
        return a.truncf(b, acc, float32, bfloat16)

    maps = [[t, j], [t, o]] + [[t, constant(i), j] for i in range(4)]
    maps += [[t, constant(i), o] for i in range(4)]
    mixed = em.map([m, 4, h], mix, torch.bfloat16, [x, post] + [residual]*4 + [comb]*4,
                   [affine_map(3, axes) for axes in maps])
    dots, sums = _head_reductions(em, *mixed, *fn)

    def gate(b, dot, ss, s, bias, _):
        mean = a.mulf(b, ss, a.const(b, float_literal(1 / (4*h))))
        denom = a.addf(b, math.sqrt(b, mean), a.const(b, float_literal(p.norm_eps)))
        one = a.const(b, 1.)
        z = math.fma(b, a.mulf(b, dot, a.divf(b, one, denom)), s, bias)
        e = math.exp2(b, a.mulf(b, z, a.const(b, "0xBFB8AA3B")))
        return a.addf(b, a.divf(b, one, a.addf(b, e, one)), a.const(b, float_literal(p.hc_eps)))

    gates = em.map([m, 4], gate, inputs=[dots, sums, scale, base],
                   maps=[identity_map(2), affine_map(2, [t]), affine_map(2, [constant(0)]), affine_map(2, [o])])
    streams = [affine_map(2, [t, constant(i), o]) for i in range(4)]

    def collapse(b, *args):
        acc = None
        for i in range(4):
            v = a.mulf(b, args[i], a.extf(b, args[4+i], bfloat16, float32))
            acc = v if acc is None else a.addf(b, acc, v)
        return a.truncf(b, acc, float32, bfloat16)

    y = em.map([m, h], collapse, torch.bfloat16, [gates]*4 + [mixed]*4,
               [affine_map(2, [t, constant(i)]) for i in range(4)] + streams)
    squares = pointwise(em, a.mulf, y, y)
    total = reduction(em, a.addf, squares, [1])

    def norm(b, v, ss, w, _):
        mean = a.mulf(b, ss, a.const(b, float_literal(1 / h)))
        inv = math.rsqrt(b, a.addf(b, mean, a.const(b, float_literal(p.rms_eps))))
        f = a.mulf(b, a.extf(b, v, bfloat16, float32), inv)
        return a.truncf(b, a.mulf(b, f, a.extf(b, w, bfloat16, float32)), float32, bfloat16)

    outputs = [em.map([m, h], norm, torch.bfloat16, [y, total, weight],
                      [identity_map(2), affine_map(2, [t]), affine_map(2, [o])])]
    if p.aux:
        def mean(b, *args):
            acc = a.const(b, 0.)
            for v in args[:4]:
                acc = a.addf(b, acc, a.extf(b, v, bfloat16, float32))
            return a.truncf(b, a.mulf(b, acc, a.const(b, 0.25)), float32, bfloat16)

        outputs.append(em.map([m, h], mean, torch.bfloat16, [mixed]*4, streams))
    if regions:
        outputs = em.region(start, "_result", *outputs)
    for pair in outputs:
        arg = em.fresh("out"), memref_type(pair[1], torch.bfloat16)
        em.args.append(arg)
        bufferization.materialize_in_destination(em, em.typed(pair), arg)
    return em.module(em.kind, em.args)
