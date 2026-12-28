"""Shared attention contractions, partial normalization and FX decode attributes."""
import torch

from aic.core.dialects import arith as a, bufferization, linalg, math
from aic.core.dialects.affine_map import affine_map, dim, identity_map
from aic.core.dtypes import bfloat16, float32
from aic.core.ir import asm
from aic.core.ir.builder import Value

from .common import Rows, fx_arg, memref_type, tensor_type
from .compute import pointwise, reduction


def attention_options(node, role):
    """Keep the unrounded scale and native arithmetic for a matched decode."""
    if role in ("sm", "view"):
        return {}
    attrs = {"aic.tag": asm.string(f"attn:{role}:0")}
    if role == "scale":
        attrs["aic.scalar"] = asm.float_attr(node.args[1], float32)
        return {"attrs": attrs, "native": True}
    return {"attrs": attrs}


def decode_signature(roles):
    """Keep only the axis and slice facts for a closed, typed FX decode."""
    nodes = {role: node for node, role in roles.items()}
    axes = tuple(tuple(sorted(fx_arg(nodes[key], i + 1, f"dim{i}") % 3 for i in range(2)))
                 for key in ("tq", "tkv", "tp") if key in nodes)
    view = nodes["view"]
    bounds = (fx_arg(view, 1, "dim", 0) % 3, fx_arg(view, 2, "start"), fx_arg(view, 3, "end"))
    return "mla_decode_fx", axes, fx_arg(nodes["sm"], 1, "dim") % 3, bounds


def contract(em, lhs, rhs, shape, axes, init=None):
    ty = tensor_type(shape)
    if init is None:
        init = linalg.fill(em, a.const(em, 0.), (em.empty(shape, torch.float32), ty))

    def accumulate(b, x, y, total):
        return Value(math.fma(b, a.extf(b, x, bfloat16, float32),
                              a.extf(b, y, bfloat16, float32), total), float32)

    maps = [affine_map(5, [dim(i) for i in order]) for order in (*axes, (0, 1, 2, 3))]
    out = linalg.generic(em, [em.typed(lhs), em.typed(rhs)], [(init, ty)], maps,
                         linalg.iterator_types(5, (4,)), accumulate)
    return out, shape


def merge_partials(em, parts, maxima, sums, sink, *, direct=False):
    def mask(b, x, d):
        return a.select(b, a.cmpf(b, a.FCmp.OGT, d, a.const(b, 0.)), x, a.const(b, "0xFF800000"))

    active = pointwise(em, mask, maxima, sums)
    peak = reduction(em, a.maxnumf, active, [1])

    def normalize(b, x, s):
        v = a.maxnumf(b, x, s)
        inf = a.cmpf(b, a.FCmp.OEQ, math.absf(b, v), a.const(b, "0x7F800000"))
        return a.select(b, inf, a.const(b, 0.), v)

    base = pointwise(em, normalize, peak, sink)

    def exp(b, x, m):
        return Value(math.exp2(b, a.mulf(b, a.subf(b, x, m), a.const(b, "0x3FB8AA3B"))), float32)

    weights = em.map(active[1], lambda b, x, m, _: exp(b, x, m), inputs=(active, base),
                     maps=(identity_map(3), affine_map(3, [dim(0), dim(2)])))
    total = reduction(em, a.addf, pointwise(em, a.mulf, weights, sums), [1])

    def inverse(b, d, m, s):
        denom = a.addf(b, exp(b, s, m), d)
        if direct:
            return denom
        valid = a.andi(b, a.cmpf(b, a.FCmp.OGT, denom, a.const(b, 0.)),
                       a.cmpf(b, a.FCmp.UNE, s, a.const(b, "0x7F800000")))
        return a.select(b, valid, a.divf(b, a.const(b, 1.), denom), a.const(b, 0.))

    inv = pointwise(em, inverse, total, base, sink)
    weighted = em.map(parts[1], lambda b, x, w, _: a.mulf(b, x, w), inputs=(parts, weights),
                      maps=(identity_map(4), affine_map(4, [dim(i) for i in range(3)])))
    numerator = reduction(em, a.addf, weighted, [1])
    if direct:
        # MLA divides directly and masks even a nonfinite numerator.
        def divide(b, x, d, s, _):
            valid = a.andi(b, a.cmpf(b, a.FCmp.OGT, d, a.const(b, 0.)),
                           a.cmpf(b, a.FCmp.UNE, s, a.const(b, "0x7F800000")))
            return a.truncf(b, a.select(b, valid, a.divf(b, x, d), a.const(b, 0.)), float32, bfloat16)

        return em.map(numerator[1], divide, torch.bfloat16, (numerator, inv, sink),
                      (identity_map(3), affine_map(3, [dim(0), dim(1)]), affine_map(3, [dim(1)])))
    return em.map(numerator[1], lambda b, x, r, _: a.truncf(b, a.mulf(b, x, r), float32, bfloat16),
                  torch.bfloat16, (numerator, inv), (identity_map(3), affine_map(3, [dim(0), dim(1)])))


def import_combine(tokens, tiles, *, regions, direct=False):
    em = Rows("mla_combine" if direct else "hca_combine", tokens)
    stats = [tokens, tiles, 16]
    partial = em.operand([*stats, 512])
    maximum, sums = em.operand(stats), em.operand(stats)
    sink = em.operand([16])
    start = len(em.lines)
    result = merge_partials(em, partial, maximum, sums, sink, direct=direct)
    if regions:
        result, = em.region(start, "_result", result)
    arg = em.fresh("out"), memref_type(result[1], torch.bfloat16)
    em.args.append(arg)
    bufferization.materialize_in_destination(em, em.typed(result), arg)
    return em.module(em.kind, em.args)
