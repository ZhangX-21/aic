"""SiTU with one BF16 rounding boundary before group quantization."""
import torch

from aic.core.dialects import arith as a, bufferization, math, tensor
from aic.core.dialects.affine_map import affine_map, constant, dim
from aic.core.dtypes import bfloat16, float32
from ..common import Rows, float_literal, memref_type, tensor_type
from ..quant import quantize_mx


def import_situ(p, *, regions):
    m, h = p.rows, p.hidden
    em = Rows("situ_quant", m)
    source = em.operand([m, 2*h], torch.bfloat16)
    start = len(em.lines)
    shape = [m, 2, h]
    halves = tensor.reshape(em, em.typed(source), [[0], [1, 2]],
                            tensor_type(shape, torch.bfloat16), output_shape=shape), shape
    em.dt[halves[0]] = torch.bfloat16

    def activate(b, g, u, _):
        gate = a.extf(b, g, bfloat16, float32)
        up = a.extf(b, u, bfloat16, float32)
        afn = a.FastMathFlags.AFN if p.fast_activation else None
        capped = math.tanh(b, a.mulf(b, gate, a.const(b, 0.25)), fastmath=afn)
        exp = math.exp2(b, a.mulf(b, gate, a.const(b, "0xBFB8AA3B")))
        one = a.const(b, 1.)
        sigmoid = a.divf(b, one, a.addf(b, one, exp), fastmath="arcp" if p.fast_activation else None)
        active = a.mulf(b, a.mulf(b, a.const(b, 4.), capped), sigmoid)
        linear = math.tanh(b, a.mulf(b, up, a.const(b, float_literal(0.04))), fastmath=afn)
        value = a.mulf(b, active, a.mulf(b, a.const(b, 25.), linear))
        return a.truncf(b, value, float32, bfloat16)

    maps = [affine_map(2, [dim(0), constant(i), dim(1)]) for i in range(2)]
    y = em.map([m, h], activate, torch.bfloat16, [halves]*2, maps)
    results = list(quantize_mx(em, y, divide=True, ignore_nan=True))
    if p.return_activation:
        results.append(y)
    if regions:
        return em.finish(start, *results)
    for pair in results:
        arg = em.fresh("out"), memref_type(pair[1], em.dtype_of(pair[0]))
        em.args.append(arg)
        bufferization.materialize_in_destination(em, em.typed(pair), arg)
    return em.module(em.kind, em.args)
