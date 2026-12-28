"""Normalized transforms with explicit rounding semantics."""
import torch

from aic.core.dtypes import bfloat16, float32
from aic.core.dialects import arith, linalg, math, tensor

from .common import UnsupportedOp, check_rows, fx_arg, tensor_type
from .compute import pointwise
from .registry import lower


@torch.compiler.allow_in_graph
def hadamard128(x: torch.Tensor, round_bf16: bool) -> torch.Tensor:
    if x.size(-1) != 128:
        raise ValueError("hadamard128 requires 128 columns")
    return hadamard(x, round_bf16)


def hadamard(x: torch.Tensor, round_bf16: bool) -> torch.Tensor:
    n = x.size(-1)
    if n <= 0 or n & (n - 1):
        raise ValueError("Hadamard width must be a power of two")
    for i in range(n.bit_length() - 1):
        width = 1 << i
        lo, hi = x.reshape(-1, 2, width).unbind(1)
        x = torch.cat((lo + hi, lo - hi), -1).reshape_as(x)
    x = x * (n ** -0.5)
    return x.bfloat16().float() if round_bf16 else x


@lower(hadamard128, hadamard, op_kind="hadamard",
       semantics=lambda node: {"rounding": "bf16" if fx_arg(node, 1, "round_bf16") else "fp32"})
def _hadamard(em, node, args):
    width = 128 if node.target is hadamard128 else None
    return emit_hadamard(em, args[0], fx_arg(node, 1, "round_bf16"), width=width)


def emit_hadamard(em, x, rounded, *, width=None):
    shape = check_rows(em, x, width=width)
    n = shape[-1]
    if n & (n - 1):
        raise UnsupportedOp("Hadamard width must be a power of two")
    if type(rounded) is not bool:
        raise UnsupportedOp("expected constant Hadamard rounding mode")

    def butterfly(r, value):
        *prefix, j = [linalg.index(r, axis) for axis in range(len(shape))]
        other = tensor.extract(r, (x[0], tensor_type(shape)), [*prefix, arith.xori(r, j, mask)])
        low = arith.cmpi(r, arith.ICmp.EQ, arith.andi(r, j, mask), 0)
        return arith.addf(r, arith.select(r, low, value, arith.negf(r, value)), other)

    for i in range(n.bit_length() - 1):
        mask = 1 << i
        x = pointwise(em, butterfly, x)

    def normalize(r, v):
        y = arith.mulf(r, v, math.rsqrt(r, arith.const(r, float(n))))
        if rounded:
            y = arith.extf(r, arith.truncf(r, y, float32, bfloat16), bfloat16, float32)
        return y

    return pointwise(em, normalize, x)
