"""LayerNorm and RMSNorm. Statistics and affine computation use FP32."""
from math import prod

import torch

from aic.core.dialects import arith, linalg, math
from aic.core.dialects.affine_map import affine_map, constant, dim, identity_map
from aic.core.dtypes import float32
from aic.core.ir.builder import Value

from .common import (
    HALF_DTYPES, UnsupportedOp, bf16_matrix, check_rows, finite_fp32, float_literal, fx_arg, reference_fma,
    tensor_arg, tensor_tuple, tensor_type,
)
from .compute import pointwise, reduce_mean, reduction
from .registry import lower


def _norm_args(em, node):
    x = tensor_arg(em, node, 0, "input")
    dtype = em.dtype_of(x[0])
    if dtype not in (torch.float32, *HALF_DTYPES):
        raise UnsupportedOp("normalization requires an FP32, BF16 or FP16 input")
    normalized = fx_arg(node, 1, "normalized_shape")
    if (not isinstance(normalized, (tuple, list)) or not normalized
            or any(type(n) is not int or n <= 0 for n in normalized)
            or list(normalized) != x[1][-len(normalized):]):
        raise UnsupportedOp("normalization requires a static, nonempty normalized suffix")
    weight = tensor_arg(em, node, 2, "weight", optional=True)
    if weight is not None and (weight[1] != list(normalized) or em.dtype_of(weight[0]) not in (dtype, torch.float32)):
        raise UnsupportedOp("normalization weight shape or dtype")
    return x, range(-len(normalized), 0), weight


def _rms_args(em, node):
    x, dims, weight = _norm_args(em, node)
    if (node.target is torch.ops.aten._fused_rms_norm.default and weight is not None
            and em.device is not None and em.device.type == "cuda" and em.dtype_of(x[0]) != em.dtype_of(weight[0])):
        raise UnsupportedOp("CUDA fused RMSNorm requires matching input and weight types")
    eps = fx_arg(node, 3, "eps")
    eps = torch.finfo(torch.float32).eps if eps is None else eps
    return x, dims, weight, eps


def _rms_attrs(node):
    eps = fx_arg(node, 3, "eps")
    attrs = {"normalized_rank": str(len(fx_arg(node, 1, "normalized_shape"))),
             "weighted": "true" if fx_arg(node, 2, "weight") is not None else "false"}
    if eps is not None:
        attrs["eps"] = str(float(eps))
    return attrs


@lower(torch.nn.functional.rms_norm, torch.rms_norm, op_kind="rms_norm", family="reduction",
       semantics=_rms_attrs, fusion_only=True)
@lower(torch.ops.aten.rms_norm.default, torch.ops.aten._fused_rms_norm.default, op_kind="rms_norm",
       family="reduction", semantics=_rms_attrs)
def _rms_norm(em, node, args):
    y, rstd = rms_norm(em, *_rms_args(em, node))
    return tensor_tuple(y, rstd) if node.target is torch.ops.aten._fused_rms_norm.default else y


def rms_norm(em, x, dims, weight, eps):
    if not finite_fp32(eps):
        raise UnsupportedOp("rms_norm requires a finite FP32 epsilon")
    dtype = em.dtype_of(x[0])

    def inverse_rms(b, mean):
        shifted = arith.addf(b, mean, arith.const(b, float_literal(eps)))
        return math.rsqrt(b, shifted)

    def normalize(b, v, scale, w):
        y = arith.mulf(b, v, scale)
        return y if w is None else arith.mulf(b, y, w)

    square = pointwise(em, arith.mulf, x, x)
    rstd = reduce_mean(em, square, dims, keepdim=True, then=inverse_rms)
    y = pointwise(em, normalize, x, rstd, weight, dtype=dtype)
    return y, rstd


def _sum_squares(em, x, dims):
    """Accumulate centered squares with a single FP32 FMA per element."""
    value, shape = x
    rank = len(shape)
    axes = [i % rank for i in dims]
    rows = [1 if i in axes else size for i, size in enumerate(shape)]
    dest = affine_map(rank, [constant(0) if i in axes else dim(i) for i in range(rank)])
    ty = tensor_type(rows)
    init = linalg.fill(em, arith.const(em, 0.0), (em.empty(rows, torch.float32), ty))
    total = linalg.generic(
        em, [(value, tensor_type(shape))], [(init, ty)],
        [identity_map(rank), dest], linalg.iterator_types(rank, axes),
        lambda r, v, acc: Value(math.fma(r, v, v, acc), float32),
    )
    return total, rows


def _layer_norm_body(em, x, dims, weight, bias, eps, output_dtype, *, fused_square=False):
    if not finite_fp32(eps):
        raise UnsupportedOp("layer_norm requires a finite FP32 epsilon")
    count = prod(x[1][d] for d in dims)

    def inverse(r, total):
        shifted = math.fma(r, total, arith.const(r, float_literal(1 / count)), arith.const(r, float_literal(eps)))
        return math.rsqrt(r, shifted)

    def affine(r, v, scale, w, b):
        y = arith.mulf(r, v, scale)
        if w is None:
            return y if b is None else arith.addf(r, y, b)
        return arith.mulf(r, y, w) if b is None else math.fma(r, w, y, b)

    promoted = x if em.dtype_of(x[0]) == torch.float32 else pointwise(em, lambda r, v: v, x)
    mean = reduce_mean(em, promoted, dims, keepdim=True)
    centered = pointwise(em, arith.subf, promoted, mean)
    if fused_square:
        squares = _sum_squares(em, centered, dims)
    else:
        square = pointwise(em, arith.mulf, centered, centered)
        squares = reduction(em, arith.addf, square, dims, keepdim=True)
    rstd = pointwise(em, inverse, squares, attrs={"aic.scalar": f"{eps:.17e} : f64"})
    y = pointwise(em, affine, centered, rstd, weight, bias, dtype=output_dtype)
    return y, mean, rstd


def _layer_semantics(node):
    axes = range(-len(fx_arg(node, 1, "normalized_shape")), 0)
    return {"axis": ",".join(map(str, axes)), "accumulation": "fp32",
            "epsilon": str(fx_arg(node, 4, "eps", 1e-5))}


@lower(torch.ops.aten.layer_norm.default, torch.ops.aten.native_layer_norm.default,
       op_kind="layer_norm", family="reduction", semantics=_layer_semantics)
def _layer_norm(em, node, args):
    x, dims, weight = _norm_args(em, node)
    dtype = em.dtype_of(x[0])
    bias = tensor_arg(em, node, 3, "bias", optional=True)
    suffix = x[1][-len(dims):]
    if bias is not None and bias[1] != suffix:
        raise UnsupportedOp("layer_norm bias shape")
    if any(t is not None and em.dtype_of(t[0]) != dtype for t in (weight, bias)):
        raise UnsupportedOp("layer_norm affine dtype must match input")
    if not em.gpu and dtype != torch.float32:
        raise UnsupportedOp("CPU layer_norm requires FP32")
    eps = fx_arg(node, 4, "eps", 1e-5)
    results = _layer_norm_body(em, x, dims, weight, bias, eps, dtype)
    return tensor_tuple(*results) if node.target is torch.ops.aten.native_layer_norm.default else results[0]


@torch.compiler.allow_in_graph
def layer_norm_fp32(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
    if not weight.ndim or weight.shape != bias.shape or x.shape[-weight.ndim:] != weight.shape:
        raise ValueError("expected matching nonempty affine suffix")
    if x.ndim != 2 or weight.shape != (128,):
        axes = tuple(range(-weight.ndim, 0))
        values = x.float()
        centered = values - values.mean(axes, keepdim=True)
        inv = torch.rsqrt(centered.square().mean(axes, keepdim=True) + eps)
        return reference_fma(weight, centered * inv, bias)
    # Reference order for a 128-element row. Preserve the four-element sums before the butterfly.
    def row_sum(values, square=False):
        a, b, c, d = values.reshape(-1, 32, 4).unbind(-1)
        acc = torch.zeros_like(a)
        for v in (a, b, c, d):
            acc = reference_fma(v, v, acc) if square else acc + v
        for mask in (16, 8, 4, 2, 1):
            acc = acc + acc[:, torch.arange(32, device=x.device) ^ mask]
        return acc[:, :1]

    x = x.float()
    centered = x - row_sum(x) / 128
    inv = torch.rsqrt(row_sum(centered, True) / 128 + eps)
    return reference_fma(weight, centered * inv, bias)


@lower(layer_norm_fp32, tensors=3, op_kind="layer_norm", family="reduction",
       semantics=lambda n: {"axis": "affine_suffix", "accumulation": "fp32", "epsilon": str(fx_arg(n, 3, "eps"))})
def _layer_norm_fp32(em, node, args):
    x, weight, bias = args
    shape = check_rows(em, x, torch.bfloat16)
    suffix = weight[1]
    if (not suffix or suffix != shape[-len(suffix):] or bias[1] != suffix
            or any(em.dtype_of(v) != torch.float32 for v, _ in (weight, bias))):
        raise UnsupportedOp("expected matching FP32 affine suffix")
    dims = range(-len(suffix), 0)
    return _layer_norm_body(em, x, dims, weight, bias, fx_arg(node, 3, "eps"), torch.float32,
                            fused_square=len(shape) == 2 and suffix == [128])[0]


def inv_rms(x, eps):
    return torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)


@lower(inv_rms, op_kind="mla_inv_rms",
       semantics=lambda n: {"epsilon": str(n.args[1])})
def _inv(em, node, args):
    return emit_inv_rms(em, args[0], fx_arg(node, 1, "eps"))


def emit_inv_rms(em, operand, eps):
    _, width = bf16_matrix(em, operand)
    if not finite_fp32(eps) or eps <= 0:
        raise UnsupportedOp("invalid epsilon")
    total = _sum_squares(em, pointwise(em, lambda r, x: x, operand), [-1])

    def inverse(r, v):
        mean = arith.divf(r, v, arith.const(r, float(width)))
        return math.rsqrt(r, arith.addf(r, mean, arith.const(r, float_literal(eps))))

    return pointwise(em, inverse, total, attrs={"aic.scalar": f"{eps:.17e} : f64"})
