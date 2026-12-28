"""Pure contraction of MLA query or value heads, including the destination layout."""
import torch

from aic.core.dialects import arith, bufferization, compute, linalg, math, tensor
from aic.core.dialects.affine_map import affine_map, dim, identity_map
from aic.core.dtypes import bfloat16, float32
from aic.core.ir.builder import Value
from ..common import ImporterEmitter, memref_type, tensor_type


def import_projection(p, output_stride, *, table_rows=None):
    em = ImporterEmitter()
    t, h, k, n = p.tokens, p.heads, p.k, p.n
    shape = [h, t, n]
    dt = torch.bfloat16
    args = []
    operands = []
    rope = table_rows is not None
    if rope and (p.head_stride != k + 64 or type(table_rows) is not int or table_rows <= 0):
        raise ValueError("expected a 64-column rotary suffix and a positive table size")
    for name, dims, strides in (("%x", [t, h, k + 64 if rope else k], [h * p.head_stride, p.head_stride, 1]),
                                ("%weight", [h, k, n], None)):
        args.append((name, memref_type(dims, dt, strides)))
        operands.append((em.input_tensor(args[-1], dims, dt), tensor_type(dims, dt)))
    if rope:
        from .decode import rotary_pair

        args.extend([("%table", memref_type([table_rows, 64], torch.float32)),
                     ("%positions", memref_type([t], torch.int64))])
        table = em.input_tensor(args[2], [table_rows, 64], torch.float32), tensor_type([table_rows, 64])
        positions = em.input_tensor(args[3], [t], torch.int64), tensor_type([t], torch.int64)
    start = len(em.lines)
    if rope:
        source = operands[0]

        def view(offset, width):
            dims = [t, h, width]
            ty = tensor_type(dims, dt)
            return tensor.extract_slice(em, source, [0, 0, offset], dims, ty), ty

        operands[0] = view(0, k)
        suffix = view(k, 64)
    result, ty = _contract(em, operands, shape, (1, 0, 3), (0, 3, 2))
    outputs = [(result, ty)]
    args.append(("%out", memref_type(shape, dt, output_stride)))
    if rope:
        rotated = linalg.generic(
            em, [suffix, positions], [(em.empty([t, h, 64], dt), suffix[1])],
            [identity_map(3), affine_map(3, [dim(0)]), identity_map(3)], linalg.iterator_types(3),
            lambda r, x, pos, dst: rotary_pair(r, suffix, table, pos))
        outputs.append((rotated, suffix[1]))
        # The module binds this logical destination to the original query suffix.
        args.append(("%rotated", memref_type([t, h, 64], dt, [h * p.head_stride, p.head_stride, 1])))
    body = em.lines[start:]
    del em.lines[start:]
    kind = "mla_bmm_kc_rope" if rope else "mla_bmm"
    results = compute.compute(em, kind, "mla_projection", body, outputs)
    for value, (_, ty), dst in zip(results, outputs, args[-len(outputs):], strict=True):
        bufferization.materialize_in_destination(em, (value, ty), dst)
    return em.module("mla_projection", args)


def _contract(em, operands, shape, lhs_axes, rhs_axes):
    dt = torch.bfloat16
    acc = tensor_type(shape, torch.float32)
    zero = arith.const(em, 0., float32)
    init = linalg.fill(em, zero, (em.empty(shape, torch.float32), acc))

    def accumulate(region, a, b, total):
        lhs = arith.extf(region, a, bfloat16, float32)
        rhs = arith.extf(region, b, bfloat16, float32)
        return Value(math.fma(region, lhs, rhs, total), float32)

    maps = [affine_map(4, [dim(i) for i in axes]) for axes in (lhs_axes, rhs_axes, (0, 1, 2))]
    product = linalg.generic(em, operands, [(init, acc)], maps,
                             linalg.iterator_types(4, reduced_dims=(3,)), accumulate)
    ty = tensor_type(shape, dt)
    result = linalg.generic(em, [(product, acc)], [(em.empty(shape, dt), ty)],
                            [identity_map(3)] * 2, linalg.iterator_types(3),
                            lambda r, x, dst: arith.truncf(r, x, float32, bfloat16))
    return result, ty


def import_postmix(tokens, *, head_major=True):
    """Mix head-major or token-major attention without materializing a transpose."""
    em = ImporterEmitter()
    dt = torch.bfloat16
    shape = [tokens, 16, 256]
    args, operands = [], []
    attention = [64, tokens, 256] if head_major else [tokens, 64, 256]
    for name, dims in (("%mix", [16, 64]), ("%attention", attention)):
        args.append((name, memref_type(dims, dt)))
        operands.append((em.input_tensor(args[-1], dims, dt), tensor_type(dims, dt)))
    args.append(("%out", memref_type(shape, dt)))
    start = len(em.lines)
    axes = (3, 0, 2) if head_major else (0, 3, 2)
    result, ty = _contract(em, operands, shape, (1, 3), axes)
    body = em.lines[start:]
    del em.lines[start:]
    value, = compute.compute(em, "mla_postmix_bmm", "mla_postmix", body, [(result, ty)])
    bufferization.materialize_in_destination(em, (value, ty), args[-1])
    return em.module("mla_postmix", args)
