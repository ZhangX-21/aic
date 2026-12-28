"""Binary elementwise ops: add, sub, mul, div. A python scalar on the right-hand side makes the op a unary one on the tensor."""

import torch

from aic.core.dialects import arith

from .common import UnsupportedOp, fx_arg, node_dtype, broadcast_shape, finite_fp32, round_float32, float_literal
from .registry import lower


def binary(em, op, lhs, rhs, *, dtype=None, attrs=None, native=False):
    """Build tensor or scalar arithmetic without consulting an FX call."""
    a, sa = lhs
    if type(rhs) in (int, float):
        dtype = dtype or em.dtype_of(a)
        if not finite_fp32(rhs):
            raise UnsupportedOp("nonfinite or out-of-range scalar")
        value = round_float32(rhs)
        if op is arith.divf and value == 0:
            raise UnsupportedOp("division by a scalar rounded to zero")

        def scalar(region, x):
            rhs = arith.const(region, float_literal(value), x.ty)
            return op(region, x, rhs, x.ty)

        return em.elementwise(sa, [lhs], scalar, out_dtype=dtype, attrs=attrs, native=native), list(sa)
    if not isinstance(rhs, tuple) or len(rhs) != 2:
        raise UnsupportedOp("expected a numeric scalar or tensor operand")
    b, sb = rhs
    dtype = dtype or torch.promote_types(em.dtype_of(a), em.dtype_of(b))
    out = broadcast_shape(sa, sb)
    result = em.elementwise(out, [lhs, rhs], lambda r, x, y: op(r, x, y, x.ty),
                            out_dtype=dtype, attrs=attrs, native=native)
    return result, out


def add(em, lhs, rhs, **options):
    return binary(em, arith.addf, lhs, rhs, **options)


def mul(em, lhs, rhs, **options):
    return binary(em, arith.mulf, lhs, rhs, **options)


def div(em, lhs, rhs, **options):
    return binary(em, arith.divf, lhs, rhs, **options)


def _rhs(node, args):
    return args[1] if len(args) == 2 else fx_arg(node, 1, "other")


@lower(torch.ops.aten.add.Tensor, torch.ops.aten.add.Scalar, tensors=2, scalar_rhs=True, op_kind="add", family="elementwise")
def _add(em, node, args):
    return add(em, args[0], _rhs(node, args), dtype=node_dtype(node, em, args))


@lower(torch.ops.aten.sub.Tensor, torch.ops.aten.sub.Scalar, tensors=2, scalar_rhs=True, op_kind="sub", family="elementwise")
def _sub(em, node, args):
    return binary(em, arith.subf, args[0], _rhs(node, args), dtype=node_dtype(node, em, args))


@lower(torch.ops.aten.mul.Tensor, torch.ops.aten.mul.Scalar, tensors=2, scalar_rhs=True, op_kind="mul", family="elementwise")
def _mul(em, node, args, *, attrs=None, native=False):
    return mul(em, args[0], _rhs(node, args), dtype=node_dtype(node, em, args), attrs=attrs, native=native)


@lower(torch.ops.aten.div.Tensor, torch.ops.aten.div.Scalar, tensors=2, scalar_rhs=True, op_kind="div", family="elementwise")
def _div(em, node, args):
    rhs = _rhs(node, args)
    dtype = node_dtype(node, em, args)
    # ATen CUDA tensor/scalar division rounds the reciprocal to FP32 before
    # multiplying. Keep this rounding at the FX boundary, separate from div().
    if type(rhs) in (int, float) and em.device is not None and em.device.type == "cuda":
        if not finite_fp32(rhs) or round_float32(rhs) == 0:
            raise UnsupportedOp("invalid CUDA scalar divisor")
        return mul(em, args[0], 1.0 / round_float32(rhs), dtype=dtype)
    return div(em, args[0], rhs, dtype=dtype)
