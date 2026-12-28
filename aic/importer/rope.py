"""NeoX rotation and interleaved BF16 RoPE."""

import torch

from aic.core.dialects import arith, linalg, math, tensor
from aic.core.dialects.affine_map import affine_map, constant, dim, identity_map
from aic.core.dtypes import bfloat16, float32, index, int64
from aic.core.ir import asm
from aic.core.ir.builder import Value
from aic.core.rope import rotate_components

from .common import UnsupportedOp, check_rows, element_type, finite_fp32, float_literal, fx_arg, reference_fma, tensor_type
from .compute import pointwise
from .registry import OpSpec, lower


def _normalize(em, x, shape, eps):
    """The 16 FMAs and XOR sums fix FP32 rounding order before BF16 rotation."""
    lanes = [*shape[:2], 32]
    ty = tensor_type(lanes)
    src = x, tensor_type(shape, torch.bfloat16)

    def squares(r, dest):
        t, h, lane = [linalg.index(r, i) for i in range(3)]
        base = arith.muli(r, lane, 8)
        acc = arith.const(r, 0.0)
        for offset in (0, 256):
            for j in range(8):
                v = tensor.extract(r, src, [t, h, arith.addi(r, base, offset + j)])
                v = arith.extf(r, v, bfloat16, float32)
                acc = math.fma(r, v, v, acc)
        return Value(acc, float32)

    def stage(r, value, dest):
        t, h, lane = [linalg.index(r, i) for i in range(3)]
        peer = tensor.extract(r, (total, ty), [t, h, arith.xori(r, lane, mask)])
        return arith.addf(r, value, peer)

    total = linalg.generic(em, [], [(em.empty(lanes), ty)], [identity_map(3)],
                           linalg.iterator_types(3), squares)
    for mask in (16, 8, 4, 2, 1):
        total = linalg.generic(em, [(total, ty)], [(em.empty(lanes), ty)],
                               [identity_map(3)] * 2, linalg.iterator_types(3), stage)

    def normalize(r, value, acc, dest):
        mean = arith.mulf(r, acc, arith.const(r, 1.0 / 512))
        scale = math.rsqrt(r, arith.addf(r, mean, arith.const(r, float_literal(eps))))
        result = arith.mulf(r, arith.extf(r, value, bfloat16, float32), scale)
        return arith.truncf(r, result, float32, bfloat16)

    return linalg.generic(
        em, [src, (total, ty)], [(em.empty(shape, torch.bfloat16), src[1])],
        [identity_map(3), affine_map(3, [dim(0), dim(1), constant(0)]), identity_map(3)],
        linalg.iterator_types(3), normalize,
    )


def emit_rope(em, args, *, eps=None, inverse=False, tail_tag=None):
    (x, shape), (freq, table), (pos, ids) = args
    width = shape[-1] if tail_tag else 512 if eps is not None else 64
    if (len(shape) != 3 or min(shape) <= 0 or shape[-1] != width
            or em.dtype_of(x) != torch.bfloat16 or len(table) != 2 or table[0] <= 0
            or table[1] != 64 or em.dtype_of(freq) != torch.float32
            or ids != shape[:1] or em.dtype_of(pos) not in (torch.int32, torch.int64)):
        raise UnsupportedOp("expected BF16 heads, FP32 [P,64] table and integer positions [T]")
    if eps is not None:
        x = _normalize(em, x, shape, eps)
    src = x, tensor_type(shape, torch.bfloat16)
    cs = freq, tensor_type(table)

    def rotate(r, value, position, dest):
        t, h, j = [linalg.index(r, i) for i in range(3)]
        p = arith.index_cast(r, position, element_type(em.dtype_of(pos)), index)
        if tail_tag:
            negative = arith.cmpi(r, arith.ICmp.SLT, p, 0)
            p = arith.select(r, negative, arith.addi(r, p, table[0]), p, index)
        odd = arith.remui(r, j, 2)
        even = arith.subi(r, j, odd)
        col = arith.remui(r, even, 64)
        c = tensor.extract(r, cs, [p, col])
        s = tensor.extract(r, cs, [p, arith.addi(r, col, 1)])
        a = arith.extf(r, tensor.extract(r, src, [t, h, even]), bfloat16, float32)
        b = arith.extf(r, tensor.extract(r, src, [t, h, arith.addi(r, even, 1)]), bfloat16, float32)
        re, im = getattr(em, "rotation", rotate_components)(r, a, b, c, s, inverse=inverse)
        v = arith.select(r, arith.cmpi(r, arith.ICmp.EQ, odd, 0), re, im)
        rounded = arith.truncf(r, v, float32, bfloat16)
        if width == 64:
            return rounded
        return arith.select(r, arith.cmpi(r, arith.ICmp.ULT, j, width - 64), value, rounded, bfloat16)

    tag = f"qnr:{eps!r}" if eps is not None else f"rope:{int(inverse)}"
    result = linalg.generic(
        em, [src, (pos, tensor_type(ids, em.dtype_of(pos)))],
        [(em.empty(shape, torch.bfloat16), src[1])],
        [identity_map(3), affine_map(3, [dim(0)]), identity_map(3)],
        linalg.iterator_types(3), rotate, attrs={"aic.tag": asm.string(tail_tag or tag)},
    )
    em.dt[result] = torch.bfloat16
    return result, shape


def _q_norm_rope(em, node, args):
    eps = fx_arg(node, 3, "eps")
    if not finite_fp32(eps) or eps < 0:
        raise UnsupportedOp("expected constant nonnegative FP32 epsilon")
    return emit_rope(em, args, eps=float(eps))


def _rope(em, node, args):
    inverse = fx_arg(node, 3, "inverse")
    if type(inverse) is not bool:
        raise UnsupportedOp("expected constant boolean direction")
    return emit_rope(em, args, inverse=inverse)


@torch.compiler.allow_in_graph
def rope_neox(x: torch.Tensor, frequencies: torch.Tensor, positions: torch.Tensor,
              rotary_dim: int = 64) -> torch.Tensor:
    if not 0 < rotary_dim <= x.size(-1) or rotary_dim % 2 or frequencies.size(1) != rotary_dim:
        raise ValueError("expected a positive even rotation width matching the table")
    cos, sin = frequencies[positions].chunk(2, -1)
    if x.ndim == 3:
        cos, sin = cos[:, None], sin[:, None]
    half = rotary_dim // 2
    a, b, rest = x.float().split((half, half, x.size(-1) - rotary_dim), -1)
    return torch.cat((reference_fma(a, cos, -(b * sin)), reference_fma(b, cos, a * sin), rest), -1)


@lower(rope_neox, tensors=3, op_kind="rope_neox",
       semantics=lambda n: {"rotary_dim": str(fx_arg(n, 3, "rotary_dim", 64)), "pairing": "neox"})
def _rope_neox(em, node, args):
    return emit_rope_neox(em, *args, fx_arg(node, 3, "rotary_dim", 64))


def emit_rope_neox(em, x, frequencies, positions, width):
    freq, table = frequencies
    pos, ids = positions
    if em.dtype_of(x[0]) == torch.bfloat16:
        check_rows(em, x, torch.bfloat16)
        x = pointwise(em, lambda r, v: v, x)
    shape = check_rows(em, x)
    rank = len(shape)
    if (rank not in (2, 3) or type(width) is not int or not 0 < width <= shape[-1] or width % 2
            or len(table) != 2 or table[0] <= 0 or table[1] != width or em.dtype_of(freq) != torch.float32
            or ids != shape[:1] or em.dtype_of(pos) != torch.int64):
        raise UnsupportedOp("expected matching FP32 frequencies and one int64 position per row")

    def rotate(r, value, position, dest):
        *prefix, j = [linalg.index(r, axis) for axis in range(len(shape))]
        p = arith.index_cast(r, position, int64, index)
        # Extract safely even for the unrotated suffix, before the final select.
        half = width // 2
        col = arith.remui(r, j, half)
        low = arith.cmpi(r, arith.ICmp.ULT, j, half)
        peer = arith.select(r, low, arith.addi(r, col, half), col, index)
        cs = freq, tensor_type(table)
        cos = tensor.extract(r, cs, [p, col])
        sin = tensor.extract(r, cs, [p, arith.addi(r, col, half)])
        other = tensor.extract(r, (x[0], tensor_type(shape)), [*prefix, peer])
        cross = arith.mulf(r, other, sin)
        signed = arith.select(r, low, arith.negf(r, cross), cross)
        return arith.select(r, arith.cmpi(r, arith.ICmp.ULT, j, width), math.fma(r, value, cos, signed), value)

    ty = tensor_type(shape)
    result = linalg.generic(
        em, [(x[0], ty), (pos, tensor_type(ids, torch.int64))], [(em.empty(shape, torch.float32), ty)],
        [identity_map(rank), affine_map(rank, [dim(0)]), identity_map(rank)], linalg.iterator_types(rank), rotate,
    )
    return result, shape


Q_NORM_ROPE = OpSpec(_q_norm_rope, tensors=3, op_kind="q_norm_rope")
ROPE = OpSpec(_rope, tensors=3, op_kind="rope")
