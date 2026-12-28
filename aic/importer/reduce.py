"""FX argument contracts and Linalg formulas for reductions and softmax."""

import torch

from aic.core.dialects import arith
from aic.core.ir import asm

from .common import UnsupportedOp, fx_arg, tensor_arg
from .compute import pointwise, reduce_mean, reduction
from .registry import lower
from .unary import exp_approx


def _reduction_args(em, node):
    x = tensor_arg(em, node, 0, "self")
    dims = fx_arg(node, 1, "dim")
    if dims is not None and not isinstance(dims, (tuple, list)):
        raise UnsupportedOp("expected a static reduction axis list")
    keepdim = fx_arg(node, 2, "keepdim", False)
    if type(keepdim) is not bool or node.kwargs.get("dtype") not in (None, em.graph_dtype):
        raise UnsupportedOp("expected static keepdim and the graph's reduction dtype")
    return x, dims or range(len(x[1])), keepdim


@lower(torch.ops.aten.sum.dim_IntList, typed=False, op_kind="sum", family="reduction")
def _sum(em, node, args):
    return reduction(em, arith.addf, *_reduction_args(em, node))


@lower(torch.ops.aten.mean.dim, typed=False, op_kind="mean", family="reduction")
def _mean(em, node, args):
    return reduce_mean(em, *_reduction_args(em, node))


@lower(torch.ops.aten.amax.default, typed=False, op_kind="amax", family="reduction")
def _amax(em, node, args):
    return reduction(em, arith.maximumf, *_reduction_args(em, node))


@lower(torch.ops.aten._softmax.default, typed=False, op_kind="softmax", family="reduction")
def _softmax(em, node, args):
    x = tensor_arg(em, node, 0, "self")
    if fx_arg(node, 2, "half_to_float"):
        raise UnsupportedOp("softmax half_to_float")
    return softmax(em, x, fx_arg(node, 1, "dim"))


def softmax(em, x, axis):
    rank = len(x[1])
    dtype = em.dtype_of(x[0])
    if type(axis) is not int or not -rank <= axis < rank:
        raise UnsupportedOp("softmax requires a valid static axis")
    d = axis % rank
    prefix = "softmax" if d == rank - 1 else f"softmax{d}"
    group = em.n

    def tag(role):
        return {"aic.tag": asm.string(f"{prefix}:{role}:{group}")}

    def shifted_exp(b, v, m):
        return exp_approx(b, arith.subf(b, v, m, v.ty))

    maximum = reduction(em, arith.maximumf, x, [d], keepdim=True, dtype=dtype, attrs=tag("max"))
    exp = pointwise(em, shifted_exp, x, maximum, dtype=dtype, native=True, attrs=tag("exp"))
    total = reduction(em, arith.addf, exp, [d], keepdim=True, dtype=dtype, attrs=tag("sum"))
    return pointwise(em, lambda b, e, s: arith.divf(b, e, s, e.ty), exp, total, dtype=dtype, native=True, attrs=tag("div"))
