"""Pure tensor computations for MLA decode calls."""
import torch

from aic.core.dialects import arith, linalg, math, tensor
from aic.core.dialects.affine_map import affine_map, dim, identity_map
from aic.core.dtypes import bfloat16, float32, index, int64
from ..common import UnsupportedOp, bf16_matrix, tensor_tuple, tensor_type
from ..compute import pointwise
from ..registry import lower
from ..norm import inv_rms, layer_norm_fp32
from ..quant import quantize_mx, rowwise_fp8_quant, weighted_rowwise_fp8_quant
from ..rope import rope_neox
from ..transform import hadamard128


torch.fx.wrap("inv_rms")
torch.fx.wrap("layer_norm_fp32")
torch.fx.wrap("rowwise_fp8_quant")
torch.fx.wrap("weighted_rowwise_fp8_quant")
torch.fx.wrap("rope_neox")
torch.fx.wrap("hadamard128")


def indexer_k_prepare(key, weight, bias, frequencies, positions, eps):
    x = layer_norm_fp32(key, weight, bias, eps)
    x = rope_neox(x, frequencies, positions)
    x = hadamard128(x, True)
    outputs = rowwise_fp8_quant(x)
    return outputs[0], outputs[1]


def prepare_graph(eps):
    """Expose the five pure inputs in kernel order and specialize the scalar."""
    return torch.fx.symbolic_trace(lambda k, w, b, f, p: indexer_k_prepare(k, w, b, f, p, eps))


def indexer_q_prepare(q, weight, frequencies, positions, scale):
    x = rope_neox(q, frequencies, positions)
    x = hadamard128(x, False)
    outputs = weighted_rowwise_fp8_quant(x, weight, scale)
    return outputs[0], outputs[1]


def prepare_q_graph(scale):
    return torch.fx.symbolic_trace(lambda q, f, p, w: indexer_q_prepare(q, w, f, p, scale))


@torch.fx.wrap
def affine(x, inv, w):
    y = x.float() * w * inv if x.size(1) == 512 else x.float() * inv * w
    return y.bfloat16()


@torch.fx.wrap
def token_mix(mix, attention):
    return torch.matmul(mix, attention).flatten(1)


@torch.fx.wrap
def gather_mix(mix, attention):
    return torch.matmul(mix, attention.transpose(0, 1)).flatten(1)


@torch.fx.wrap
def gated_product(x, g):
    return x * g.sigmoid()


@torch.fx.wrap
def mx(x):
    v = x.float().unflatten(1, (-1, 32))
    peak = v.abs().amax(-1).clamp_min(1e-10)
    ratio = peak / 448 if x.size(1) == 1024 else peak * (1 / 448)
    e = (ratio.log2().ceil() + 127).clamp(0, 254)
    y = v * torch.exp2(127 - e).unsqueeze(-1)
    return y.flatten(1).clamp(-448, 448).to(torch.float8_e4m3fn), e.byte()


@torch.fx.wrap
def gate_outputs(x, g):
    return x.clone(), *mx(gated_product(x, g))


@torch.fx.wrap
def angles(table, pos):
    return table[pos]


@torch.fx.wrap
def rotate(q, k, cs):
    c, s = cs[:, None].chunk(2, -1)

    def apply(x):
        a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
        return torch.stack((a*c - b*s, b*c + a*s), -1).flatten(-2).bfloat16()

    return apply(q), apply(k)


def graph(kind, eps=None):
    def norm(x, w):
        y = affine(x, inv_rms(x, eps), w)
        return mx(y) if kind == "mla_qnorm" else y

    def gated(x, g):
        return mx(gated_product(x, g))

    def mix_outputs(mix, attention, g):
        y = token_mix(mix, attention)
        return gate_outputs(y, g)

    def postmix_gate(mix, attention, g):
        return gated(gather_mix(mix, attention), g)

    def rotary(q, k, table, pos):
        return rotate(q, k, angles(table, pos))

    return torch.fx.symbolic_trace({"mla_qnorm": norm, "mla_knorm": norm,
                                    "mla_postmix_gate_quant": postmix_gate,
                                    "mla_mix_outputs": mix_outputs,
                                    "mla_gatequant": gated, "mla_rope": rotary}[kind])


@lower(affine, tensors=3, op_kind="mla_affine")
def _affine(em, node, args):
    return emit_affine(em, args)


def emit_affine(em, args):
    rows, width = bf16_matrix(em, args[0])
    if (args[1][1] != [rows, 1] or em.dtype_of(args[1][0]) != torch.float32
            or args[2][1] != [width] or em.dtype_of(args[2][0]) != torch.bfloat16):
        raise UnsupportedOp("invalid RMS operands")

    def apply(r, x, inv, w):
        a, b = (w, inv) if width == 512 else (inv, w)
        return arith.mulf(r, arith.mulf(r, x, a), b)

    return pointwise(em, apply, *args, dtype=torch.bfloat16)


@lower(token_mix, tensors=2, op_kind="mla_token_mix")
@lower(gather_mix, tensors=2, op_kind="mla_gather_mix")
def _gather_mix(em, node, args):
    return emit_mix(em, args, gathered=node.target is gather_mix)


def emit_mix(em, args, *, gathered):
    from .bmm import _contract

    rows, heads = bf16_matrix(em, args[0])
    attention, shape = args[1]
    if len(shape) != 3 or shape[0 if gathered else 1] != heads or min(shape) <= 0 or em.dtype_of(attention) != torch.bfloat16:
        raise UnsupportedOp("invalid gathered attention")
    tokens, channels = shape[1 if gathered else 0], shape[2]
    operands = [(x, tensor_type(dims, torch.bfloat16)) for x, dims in args]
    product = _contract(em, operands, [tokens, rows, channels], (1, 3), (3, 0, 2) if gathered else (0, 3, 2))
    flat = [tokens, rows * channels]
    value = tensor.reshape(em, product, [[0], [1, 2]], tensor_type(flat, torch.bfloat16))
    em.dt[value] = torch.bfloat16
    return value, flat


@lower(gated_product, tensors=2, op_kind="mla_gate")
def _gate(em, node, args):
    return emit_gate(em, *args)


def emit_gate(em, operand, gate):
    if bf16_matrix(em, operand) != bf16_matrix(em, gate):
        raise UnsupportedOp("gate shape mismatch")

    def product(r, x, g):
        one = arith.const(r, 1.)
        s = arith.divf(r, one, arith.addf(r, one, math.exp(r, arith.negf(r, g))))
        rounded = arith.truncf(r, s, float32, bfloat16)
        return arith.mulf(r, x, arith.extf(r, rounded, bfloat16, float32))

    return pointwise(em, product, operand, gate, dtype=torch.bfloat16)


@lower(mx, op_kind="mla_mx")
def _mx(em, node, args):
    return tensor_tuple(*quantize_mx(em, args[0]))


@lower(gate_outputs, tensors=2, op_kind="mla_gate_outputs")
def _gate_outputs(em, node, args):
    gated = emit_gate(em, *args)
    return tensor_tuple(args[0], *quantize_mx(em, gated))


@lower(angles, tensors=2, op_kind="mla_angles")
def _angles(em, node, args):
    return emit_angles(em, args)


def emit_angles(em, args):
    (table, shape), (pos, ids) = args
    if (len(shape) != 2 or min(shape) <= 0 or shape[1] != 64 or len(ids) != 1 or ids[0] <= 0
            or em.dtype_of(table) != torch.float32 or em.dtype_of(pos) != torch.int64):
        raise UnsupportedOp("invalid rotary cache")
    sizes = ids + [64]

    def read(r, p, _):
        row = arith.index_cast(r, p, int64, index)
        return tensor.extract(r, (table, tensor_type(shape)), [row, linalg.index(r, 1)])

    y = linalg.generic(em, [(pos, tensor_type(ids, torch.int64))], [(em.empty(sizes), tensor_type(sizes))],
                       [affine_map(2, [dim(0)]), identity_map(2)], linalg.iterator_types(2), read)
    return y, sizes


def rotary_pair(r, data, coefficients, position=None):
    """GPT-J adjacent pairs with separate cosine and sine halves."""
    t, h, j = [linalg.index(r, i) for i in range(3)]
    row = t if position is None else arith.index_cast(r, position, int64, index)
    col = arith.divui(r, j, 2)
    even = arith.muli(r, col, 2)
    c = tensor.extract(r, coefficients, [row, col])
    s = tensor.extract(r, coefficients, [row, arith.addi(r, col, 32)])
    a = arith.extf(r, tensor.extract(r, data, [t, h, even]), bfloat16, float32)
    b = arith.extf(r, tensor.extract(r, data, [t, h, arith.addi(r, even, 1)]), bfloat16, float32)
    re = math.fma(r, a, c, arith.negf(r, arith.mulf(r, b, s)))
    im = math.fma(r, b, c, arith.mulf(r, a, s))
    v = arith.select(r, arith.cmpi(r, arith.ICmp.EQ, j, even), re, im)
    return arith.truncf(r, v, float32, bfloat16)


@lower(rotate, tensors=3, op_kind="mla_rotate")
def _rotate(em, node, args):
    return emit_rotate(em, args)


def emit_rotate(em, args):
    cs, sizes = args[2]
    if em.dtype_of(cs) != torch.float32:
        raise UnsupportedOp("expected FP32 coefficients")

    def apply(x):
        src, shape = x
        if (len(shape) != 3 or min(shape) <= 0 or shape[-1] != 64 or sizes != [shape[0], 64]
                or em.dtype_of(src) != torch.bfloat16):
            raise UnsupportedOp("invalid rotary head")
        data = src, tensor_type(shape, torch.bfloat16)

        def pair(r, _, dest):
            return rotary_pair(r, data, (cs, tensor_type(sizes)))

        y = linalg.generic(em, [data], [(em.empty(shape, torch.bfloat16), data[1])],
                           [identity_map(3)] * 2, linalg.iterator_types(3), pair)
        em.dt[y] = torch.bfloat16
        return y, shape

    return tensor_tuple(apply(args[0]), apply(args[1]))
