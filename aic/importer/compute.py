"""Emit Linalg regions from dialect builders and the importer's (SSA, shape) operands."""

from math import prod

import torch

from aic.core.dialects import arith, linalg
from aic.core.dialects.affine_map import affine_map, constant, dim, identity_map
from aic.core.ir.builder import Value

from .common import NEG_INF, UnsupportedOp, broadcast_shape, element_type, tensor_type


def pointwise(em, body, first, *others, dtype=torch.float32, attrs=None, native=False):
    """Give the dialect callback one scalar per argument. Reuse repeated inputs and preserve None."""
    operands = (first, *others)
    by_name = {arg[0]: arg for arg in operands if arg is not None}
    inputs = list(by_name.values())
    shape = first[1]
    for _, other in inputs[1:]:
        try:
            shape = broadcast_shape(shape, other)
        except RuntimeError as exc:
            raise UnsupportedOp(f"cannot broadcast {shape} with {other}") from exc

    def compute(region, *values):
        scalars = dict(zip(by_name, values, strict=True))
        result = body(region, *(None if arg is None else scalars[arg[0]] for arg in operands))
        # math builders return an SSA name, arith builders already carry the scalar type.
        return Value(result, values[0].ty) if type(result) is str else result

    return em.elementwise(shape, inputs, compute, out_dtype=dtype, attrs=attrs, native=native), shape


def reduction(em, op, operand, dims, keepdim=False, *, attrs=None, dtype=None):
    """Derive the identity, output shape and maps from the combiner and reduced axes."""
    a, shape = operand
    dt = dtype or em.graph_dtype
    if em.dtype_of(a) != dt:
        raise UnsupportedOp("promote reduction inputs to the accumulation type first")
    if op not in (arith.addf, arith.maximumf, arith.maxnumf):
        raise UnsupportedOp("unsupported reduction combiner")
    rank = len(shape)
    dims = tuple(dims)
    if any(type(d) is not int or not -rank <= d < rank for d in dims):
        raise UnsupportedOp("reduction requires valid static axes")
    dims = sorted(d % rank for d in dims)
    if len(set(dims)) != len(dims):
        raise UnsupportedOp("reduction requires distinct axes")

    axes = [i for i in range(rank) if keepdim or i not in dims]
    out = [1 if i in dims else shape[i] for i in axes]
    exprs = [constant(0) if i in dims else dim(i) for i in axes]
    ty = tensor_type(out, dt)
    init = em.empty(out, dt)
    initial = arith.const(em, 0.0 if op is arith.addf else NEG_INF[dt], element_type(dt))
    filled = linalg.fill(em, initial, (init, ty))
    res = linalg.generic(
        em, [(a, tensor_type(shape, dt))], [(filled, ty)],
        [identity_map(rank), affine_map(rank, exprs)], linalg.iterator_types(rank, dims),
        lambda r, x, acc: op(r, acc, x, x.ty), attrs=attrs,
    )
    em.dt[res] = dt
    return res, out


def reduce_mean(em, x, dims, keepdim=False, *, then=None):
    """Keep division and optional scalar postprocessing in the same generic."""
    dims = tuple(dims)
    total = reduction(em, arith.addf, x, dims, keepdim)
    count = prod(x[1][d] for d in dims)

    def finish(b, s):
        mean = arith.divf(b, s, arith.const(b, float(count), s.ty), s.ty)
        return mean if then is None else then(b, mean)

    return pointwise(em, finish, total)
