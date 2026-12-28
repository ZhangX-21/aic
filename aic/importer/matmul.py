"""FP32 contractions and typed batched products shared with MLA decode."""

import torch

from aic.core.dialects import arith, linalg

from .binary import add
from .common import UnsupportedOp, element_type, tensor_type
from .registry import lower


@lower(torch.ops.aten.mm.default, torch.ops.aten.bmm.default, tensors=2, typed=False, op_kind="matmul", family="contraction")
def _mm(em, node, args, *, attrs=None):
    return matmul(em, *args, attrs=attrs)


def matmul(em, lhs, rhs, *, attrs=None):
    (a, sa), (b, sb) = lhs, rhs
    if len(sa) not in (2, 3) or len(sb) != len(sa) or sa[-1] != sb[-2] or sa[:-2] != sb[:-2]:
        raise UnsupportedOp("incompatible matmul input shapes")
    out = [*sa[:-1], sb[-1]]
    dt = em.dtype_of(a)
    if dt not in (torch.float32, torch.float16, torch.bfloat16) or dt != em.dtype_of(b):
        raise UnsupportedOp("matmul requires matching operand types")
    ty = tensor_type(out, dt)
    init = em.empty(out, dt)
    zero = arith.const(em, 0.0, element_type(dt))
    filled = linalg.fill(em, zero, (init, ty))
    result = linalg.matmul(
        em, (a, tensor_type(sa, dt)), (b, tensor_type(sb, dt)), (filled, ty),
        batched=len(sa) == 3, attrs=attrs,
    )
    em.dt[result] = dt
    return result, out


@lower(torch.ops.aten.addmm.default, tensors=3, typed=False, op_kind="addmm", family="contraction")
def _addmm(em, node, args):
    if node.kwargs.get("beta", 1) != 1:
        raise UnsupportedOp("addmm beta != 1")
    return addmm(em, *args)


def addmm(em, bias, lhs, rhs):
    return add(em, matmul(em, lhs, rhs), bias, dtype=em.dtype_of(bias[0]))
