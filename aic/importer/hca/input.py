"""Pure HCA input computations. Cache mutation stays in the module ABI."""
import torch

from aic.core.dialects import arith, linalg, tensor
from aic.core.dialects.affine_map import affine_map, dim, identity_map
from aic.core.dtypes import bfloat16, float32, index
from ..common import UnsupportedOp, bf16_matrix, tensor_type
from ..compute import pointwise
from ..norm import inv_rms
from ..registry import lower


# FX wraps names in the globals of the traced function.
torch.fx.wrap("inv_rms")


@torch.fx.wrap
def promote(x):
    return x.to(dtype=torch.float32, copy=True)


@torch.fx.wrap
def dot(x, w):
    return x @ w.float().T


@torch.fx.wrap
def qrotate(x, inv, angles):
    y = x.float() * inv
    a, b = y[:, -64:].unflatten(1, (32, 2)).unbind(-1)
    c, s = angles.unflatten(1, (32, 2)).unbind(-1)
    rot = torch.stack((a*c - b*s, b*c + a*s), -1).flatten(1)
    return torch.cat((y[:, :-64], rot), 1).bfloat16()


@lower(promote, op_kind="hca_promote")
def _promote(em, node, args):
    return emit_promote(em, args)


def emit_promote(em, args):
    bf16_matrix(em, args[0])
    return pointwise(em, lambda r, x: x, args[0])


@lower(dot, tensors=2, op_kind="hca_dot")
def _dot(em, node, args):
    return emit_dot(em, args)


def emit_dot(em, args):
    (x, shape), (w, ws) = args
    n, k = bf16_matrix(em, args[1])
    if len(shape) != 2 or shape[1] != k or shape[0] <= 0 or em.dtype_of(x) != torch.float32:
        raise UnsupportedOp("expected compatible FP32 and BF16 rows")
    out = [shape[0], n]
    ty = tensor_type(out)
    zero = linalg.fill(em, arith.const(em, 0.), (em.empty(out), ty))
    maps = [affine_map(3, [dim(i), dim(j)]) for i, j in ((0, 2), (1, 2), (0, 1))]

    def accumulate(r, a, b, acc):
        return arith.addf(r, acc, arith.mulf(r, a, arith.extf(r, b, bfloat16, float32)))

    y = linalg.generic(em, [(x, tensor_type(shape)), (w, tensor_type(ws, torch.bfloat16))],
                       [(zero, ty)], maps, linalg.iterator_types(3, [2]), accumulate)
    return y, out


@lower(qrotate, tensors=3, op_kind="hca_qrotate")
def _qrotate(em, node, args):
    return emit_qrotate(em, args)


def emit_qrotate(em, args):
    (x, shape), (inv, scales), (cs, sizes) = args
    rows, width = bf16_matrix(em, args[0])
    if (width < 64 or scales != [rows, 1] or em.dtype_of(inv) != torch.float32
            or sizes != [1, 64] or em.dtype_of(cs) != torch.float32):
        raise UnsupportedOp("expected one selected rotary row and one inverse RMS per head")
    data = x, tensor_type(shape, torch.bfloat16)

    def rotate(r, v, _):
        h, j = linalg.index(r, 0), linalg.index(r, 1)
        z = arith.const(r, 0, index)
        scale = tensor.extract(r, (inv, tensor_type(scales)), [h, z])
        first = arith.const(r, width - 64, index)
        tail = arith.cmpi(r, arith.ICmp.UGE, j, first)
        offset = arith.select(r, tail, arith.subi(r, j, first), z, index)
        even = arith.muli(r, arith.divui(r, offset, 2), 2)
        angles = cs, tensor_type(sizes)
        c = tensor.extract(r, angles, [z, even])
        s = tensor.extract(r, angles, [z, arith.addi(r, even, 1)])
        real = arith.cmpi(r, arith.ICmp.EQ, offset, even)
        other = arith.select(r, real, arith.addi(r, even, 1), even, index)
        mate = tensor.extract(r, data, [h, arith.addi(r, first, other)])
        norm = arith.mulf(r, arith.extf(r, v, bfloat16, float32), scale)
        pair = arith.mulf(r, arith.extf(r, mate, bfloat16, float32), scale)
        sign = arith.select(r, real, arith.negf(r, s), s)
        y = arith.addf(r, arith.mulf(r, norm, c), arith.mulf(r, pair, sign))
        return arith.truncf(r, arith.select(r, tail, y, norm), float32, bfloat16)

    y = linalg.generic(em, [data], [(em.empty(shape, torch.bfloat16), data[1])],
                       [identity_map(2)] * 2, linalg.iterator_types(2), rotate)
    em.dt[y] = torch.bfloat16
    return y, shape


def graph(kind):
    def gate(x, w):
        return dot(promote(x), w)

    def query(x, angles):
        return qrotate(x, inv_rms(x, 1e-6), angles)

    return torch.fx.symbolic_trace({"hca_kvgate": gate, "hca_qprep": query}[kind])
