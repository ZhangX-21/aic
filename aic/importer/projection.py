"""Import one explicit MLA projection call in its public operand order."""
import torch

from aic.core.dialects import arith, bufferization, compute, linalg, math, tensor
from aic.core.dialects.affine_map import affine_map, dim, identity_map
from aic.core.dtypes import bfloat16, float32, int32
from aic.core.ir.builder import Value
from aic.problems.mla.projection import MLA_SHAPES
from .common import ImporterEmitter, memref_type, tensor_type
from .compute import pointwise


def import_projection(role, m, n, k, *, stride=None, compute_regions=False):
    if role not in MLA_SHAPES and role not in (
            "wk", "hca_qup", "hca_gate", "hca_wob", "tail_gate", "tail_output",
            "down_fp8", "down_bf16", "local_down_fp8", "local_down_bf16", "gate_up_fp8", "gate_up_bf16"):
        raise ValueError("unknown projection role")
    grouped = role != "wk"
    if (any(type(v) is not int or v <= 0 for v in (m, n, k))
            or grouped and (k % 32 or stride is not None)
            or stride is not None and (type(stride) is not int or stride < k)):
        raise ValueError("invalid projection input dimensions")
    em = ImporterEmitter()
    args = []

    def operand(shape, dtype, strides=None):
        arg = (f"%in{len(args)}", memref_type(shape, dtype, strides))
        args.append(arg)
        return em.input_tensor(arg, shape, dtype), tensor_type(shape, dtype)

    dtype = torch.float8_e4m3fn if grouped else torch.bfloat16
    internal = role in ("down_bf16", "local_down_bf16", "gate_up_bf16")
    gated = role in ("hca_wob", "tail_output")
    internal = internal or gated
    x = operand([m, k], torch.bfloat16 if internal else dtype, [stride, 1] if stride and stride != k else None)
    w = operand([n, k], dtype)
    groups = k // 32
    sx = sw = None
    if grouped:
        sw = operand([n, groups], torch.uint8)
        if not internal:
            sx = operand([m, groups], torch.uint8)

    if gated:
        gate = operand([m, k], torch.bfloat16)
    start = len(em.lines)
    if gated:
        product, _ = pointwise(em, arith.mulf, (x[0], [m, k]), (gate[0], [m, k]), dtype=torch.bfloat16)
        x = product, tensor_type([m, k], torch.bfloat16)
    if internal:
        from .quant import quantize_mx
        (codes, _), (exponents, _) = quantize_mx(em, (x[0], [m, k]), divide=not gated)
        x = codes, tensor_type([m, k], dtype)
        sx = exponents, tensor_type([m, groups], torch.uint8)
    result, shape = projection(em, x, w, m, n, k, sx=sx, sw=sw)
    ty = tensor_type(shape, torch.bfloat16)
    if role in ("hca_gate", "tail_gate"):

        def sigmoid(b, v):
            one = arith.const(b, 1.)
            return arith.divf(b, one, arith.addf(b, one, math.exp(b, arith.negf(b, v))))

        result, _ = pointwise(em, sigmoid, (result, shape), dtype=torch.bfloat16)
    if compute_regions:
        body = em.lines[start:]
        del em.lines[start:]
        # Weight row j produces output column j. SiTU consumes the two contiguous halves.
        attrs = {"halves": "gate,up"} if role in ("gate_up_bf16", "gate_up_fp8") else None
        result, = compute.compute(em, "mla_projection", role, body, [(result, ty)], attrs)
    args.append(("%out0", memref_type(shape, torch.bfloat16)))
    bufferization.materialize_in_destination(em, (result, ty), args[-1])
    return em.module("projection", args)


def projection(em, x, w, m, n, k, *, sx=None, sw=None):
    """Contract BF16 rows or MXFP8 groups, then round the FP32 accumulator once."""
    if (sx is None) != (sw is None):
        raise ValueError("expected both activation and weight scales")
    grouped = sx is not None
    groups = k // 32
    dtype = torch.float8_e4m3fn if grouped else torch.bfloat16
    zero = arith.const(em, 0.0, float32)

    def initial(shape):
        ty = tensor_type(shape, torch.float32)
        return linalg.fill(em, zero, (em.empty(shape, torch.float32), ty)), ty

    def expand(source, rows):
        shape = [rows, groups, 32]
        ty = tensor_type(shape, dtype)
        return tensor.reshape(em, source, [[0], [1, 2]], ty, output_shape=shape), ty

    def dot(b, a, c, acc):
        lhs = arith.extf(b, a, a.ty, float32)
        rhs = arith.extf(b, c, c.ty, float32)
        return arith.addf(b, acc, arith.mulf(b, lhs, rhs))

    shape = [m, n]
    partial = [m, n, groups] if grouped else shape
    rank = len(partial) + 1
    contraction = [dim(i) for i in range(2, rank)]
    value = linalg.generic(
        em, [expand(x, m), expand(w, n)] if grouped else [x, w], [initial(partial)],
        [affine_map(rank, [dim(i), *contraction]) for i in (0, 1)]
        + [affine_map(rank, [dim(i) for i in range(rank - 1)])],
        linalg.iterator_types(rank, reduced_dims=(rank - 1,)), dot,
    )
    acc_type = tensor_type(shape, torch.float32)
    if grouped:
        shift = arith.const(em, 23, int32)

        def scale(b, byte):
            # HALOps uses IEEE exponent bits directly, including codes 0 and 255.
            bits = arith.shli(b, arith.extui(b, byte, byte.ty, int32), shift, int32)
            return arith.bitcast(b, bits, int32, float32)

        def combine(b, product, weight, activation, acc):
            factor = arith.mulf(b, scale(b, weight), scale(b, activation))
            return Value(math.fma(b, product, factor, acc), float32)

        value = linalg.generic(
            em, [(value, tensor_type(partial, torch.float32)), sw, sx], [initial(shape)],
            [identity_map(3), affine_map(3, [dim(1), dim(2)]),
             affine_map(3, [dim(0), dim(2)]), affine_map(3, [dim(0), dim(1)])],
            linalg.iterator_types(3, reduced_dims=(2,)), combine,
        )

    ty = tensor_type(shape, torch.bfloat16)
    result = linalg.generic(
        em, [(value, acc_type)], [(em.empty(shape, torch.bfloat16), ty)],
        [identity_map(2)] * 2, linalg.iterator_types(2),
        lambda b, v, dest: arith.truncf(b, v, float32, bfloat16),
    )
    em.dt[result] = torch.bfloat16
    return result, shape
