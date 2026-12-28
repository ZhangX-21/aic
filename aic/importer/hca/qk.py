"""Packed KV @ Q.T with an FP32 accumulator and no score scaling."""
import torch

from aic.core.dialects import arith, bufferization, compute, linalg, math
from aic.core.dialects.affine_map import affine_map, dim
from aic.core.dtypes import bfloat16, float32
from aic.core.ir.builder import Value
from ..common import ImporterEmitter, memref_type, tensor_type


def import_qk(p, *, regions):
    em = ImporterEmitter()
    args, inputs = [], []
    for name, rows in (("%kv", p.keys), ("%q", p.heads)):
        shape = [rows, p.width]
        args.append((name, memref_type(shape, torch.bfloat16)))
        inputs.append((em.input_tensor(args[-1], shape, torch.bfloat16), tensor_type(shape, torch.bfloat16)))
    start = len(em.lines)
    shape = [p.keys, p.heads]
    ty = tensor_type(shape, torch.float32)
    zero = arith.const(em, 0., float32)
    init = linalg.fill(em, zero, (em.empty(shape, torch.float32), ty))

    def accumulate(r, key, query, acc):
        k = arith.extf(r, key, bfloat16, float32)
        q = arith.extf(r, query, bfloat16, float32)
        return Value(math.fma(r, k, q, acc), float32)

    maps = [affine_map(3, [dim(i), dim(j)]) for i, j in ((0, 2), (1, 2), (0, 1))]
    result = linalg.generic(em, inputs, [(init, ty)], maps,
                            linalg.iterator_types(3, reduced_dims=(2,)), accumulate)
    if regions:
        body = em.lines[start:]
        del em.lines[start:]
        result, = compute.compute(em, "hca_qk", "hca_qk", body, [(result, ty)])
    args.append(("%scores", memref_type(shape, torch.float32)))
    bufferization.materialize_in_destination(em, (result, ty), args[-1])
    return em.module("hca_qk", args)
