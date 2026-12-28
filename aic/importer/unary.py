"""Unary elementwise ops: activations, exp / log / sqrt / abs, pow with a scalar exponent, and the dtype cast."""

import torch

from aic.core.dialects import arith, math
from aic.core.ir.builder import Value

from .common import HALF_DTYPES, UnsupportedOp, finite_fp32, float_literal, fx_arg
from .registry import lower


def unary(em, operand, body, *, dtype=None):
    _, shape = operand
    src = em.dtype_of(operand[0])
    dtype = dtype or (src if src in HALF_DTYPES else torch.float32)
    return em.elementwise(shape, [operand], body, out_dtype=dtype), list(shape)


def _math(op):
    return lambda r, x: Value(op(r, x, x.ty), x.ty)


@lower(torch.ops.aten.relu.default, body=True, op_kind="relu", family="elementwise")
def _relu(r, x):
    return arith.maximumf(r, x, arith.const(r, 0.0, x.ty), x.ty)


def activation(em, operand, *, silu):
    def compute(r, x):
        ty = x.ty
        one = arith.const(r, 1.0, ty)
        if em.fast_math:
            scale = arith.const(r, -1.44269504, ty)
            exp = math.exp2(r, arith.mulf(r, x, scale, ty), ty)
            denom = arith.addf(r, one, exp, ty)
            sigmoid = arith.divf(r, one, denom, ty, fastmath="fast")
            return arith.mulf(r, x, sigmoid, ty) if silu else sigmoid
        exp = math.exp(r, arith.negf(r, x, ty), ty)
        return arith.divf(r, x if silu else one, arith.addf(r, one, exp, ty), ty)

    return unary(em, operand, compute)


@lower(torch.ops.aten.gelu.default, op_kind="gelu", family="elementwise")
def _gelu(em, node, args):
    return gelu(em, args[0], node.kwargs.get("approximate", "none"))


def gelu(em, operand, approximate="none"):
    if approximate not in ("none", "tanh"):
        raise UnsupportedOp("invalid GELU approximation")
    approx = approximate == "tanh"

    def compute(r, x):
        ty = x.ty
        scale = arith.const(r, 0.797884561 if approx else 0.707106781, ty)
        if approx:
            factor = arith.const(r, 0.044715, ty)
        half = arith.const(r, 0.5, ty)
        one = arith.const(r, 1.0, ty)
        if approx:
            cube = arith.mulf(r, arith.mulf(r, x, x, ty), x, ty)
            inner = arith.addf(r, x, arith.mulf(r, cube, factor, ty), ty)
            y = math.tanh(r, arith.mulf(r, inner, scale, ty), ty)
        else:
            y = math.erf(r, arith.mulf(r, x, scale, ty), ty)
        plus = arith.addf(r, one, y, ty)
        return arith.mulf(r, arith.mulf(r, x, half, ty), plus, ty)

    return unary(em, operand, compute)


@lower(torch.ops.aten.pow.Tensor_Scalar, op_kind="pow", family="elementwise")
def _pow(em, node, args):
    return power_scalar(em, args[0], fx_arg(node, 1, "exponent"))


def power_scalar(em, operand, exponent):
    if not finite_fp32(exponent):
        raise UnsupportedOp("expected finite FP32 exponent")

    def compute(r, x):
        if exponent in (2, 3):
            square = arith.mulf(r, x, x, x.ty)
            return square if exponent == 2 else arith.mulf(r, square, x, x.ty)
        power = arith.const(r, float_literal(exponent), x.ty)
        return Value(math.powf(r, x, power, x.ty), x.ty)

    return unary(em, operand, compute)


def exp_approx(r, x):
    scale = arith.const(r, 1.44269504, x.ty)
    return Value(math.exp2(r, arith.mulf(r, x, scale, x.ty), x.ty), x.ty)


@lower(torch.ops.aten.exp.default, op_kind="exp", family="elementwise")
def _exp_op(em, node, args):
    return exp(em, args[0])


def exp(em, operand):
    op = exp_approx if em.dtype_of(operand[0]) is torch.float32 else _math(math.exp)
    return unary(em, operand, op)


@lower(torch.ops.aten.tanh.default, op_kind="tanh", family="elementwise")
def _tanh(em, node, args):
    return tanh(em, args[0])


def tanh(em, operand):
    def compute(r, x):
        return Value(math.tanh(r, x, x.ty, fastmath=arith.FastMathFlags.AFN if em.fast_math else None), x.ty)

    return unary(em, operand, compute)


@lower(torch.ops.aten._to_copy.default, torch.ops.prims.convert_element_type.default)
def _to_copy(em, node, args):
    """aten._to_copy(x, dtype=...) / prims.convert_element_type(x, dtype): the explicit rounding points of a mixed-precision graph."""
    src = em.dtype_of(args[0][0])
    dst = node.kwargs.get("dtype") if node.kwargs.get("dtype") is not None else (node.args[1] if len(node.args) > 1 else src)
    dev = node.kwargs.get("device")
    if node.kwargs.get("layout") not in (None, torch.strided) or (dev is not None and torch.device(dev) != em.device):
        raise UnsupportedOp("_to_copy to another layout or device")
    return cast(em, args[0], dst)


def cast(em, operand, dst):
    a, sa = operand
    if dst is em.dtype_of(a):
        return a, list(sa)
    if dst not in (torch.float32,) + HALF_DTYPES:
        raise UnsupportedOp(f"conversion to {dst}")
    r = em.elementwise(list(sa), [(a, sa)], lambda r, x: x, out_dtype=dst)
    return r, list(sa)


@lower(torch.ops.aten.neg.default, body=True, op_kind="neg", family="elementwise")
def _neg(r, x):
    return arith.negf(r, x, x.ty)


@lower(torch.ops.aten.sqrt.default, body=True, op_kind="sqrt", family="elementwise")
def _sqrt(r, x):
    return Value(math.sqrt(r, x, x.ty), x.ty)


@lower(torch.ops.aten.rsqrt.default, body=True, op_kind="rsqrt", family="elementwise")
def _rsqrt(r, x):
    return Value(math.rsqrt(r, x, x.ty), x.ty)


@lower(torch.ops.aten.sigmoid.default, op_kind="sigmoid", family="elementwise")
def _sigmoid(em, node, args):
    return activation(em, args[0], silu=False)


@lower(torch.ops.aten.silu.default, op_kind="silu", family="elementwise")
def _silu(em, node, args):
    return activation(em, args[0], silu=True)


@lower(torch.ops.aten.abs.default, body=True, op_kind="abs", family="elementwise")
def _abs(r, x):
    return Value(math.absf(r, x, x.ty), x.ty)


@lower(torch.ops.aten.log.default, body=True, op_kind="log", family="elementwise")
def _log(r, x):
    return Value(math.log(r, x, x.ty), x.ty)
