"""Scaled FP8 contractions. ATen takes B[K,N], block scaling takes B[N,K]."""

import torch

from aic.core.dialects import arith, linalg, math, tensor
from aic.core.dialects.affine_map import affine_map, constant, dim, identity_map
from aic.core.dtypes import bfloat16, float32
from aic.core.ir import asm

from .registry import OpSpec, lower
from .common import UnsupportedOp, fx_arg, tensor_type


def _decode_blocks(em, source, scales, rows, k, *, weight):
    """Expose block axes as views so all scale reads are projected permutations."""
    if weight:
        shape = [rows // 128, 128, k // 128, 128]
        groups = [[0, 1], [2, 3]]
        scale_axes = [dim(0), dim(2)]
    else:
        shape = [rows, k // 128, 128]
        groups = [[0], [1, 2]]
        scale_axes = [dim(0), dim(1)]
    rank = len(shape)
    packed = tensor_type(shape, torch.float8_e4m3fn)
    if source[0] in em.strided_inputs:
        # expand_shape aliases dense storage. Model the runtime's contiguous copy.
        dest = em.empty([rows, k], torch.float8_e4m3fn), source[1]
        dense = linalg.generic(em, [source], [dest], [identity_map(2)] * 2,
                               linalg.iterator_types(2), lambda region, value, out: value)
        source = dense, source[1]
    expanded = tensor.reshape(em, source, groups, packed, output_shape=shape)
    decoded = tensor_type(shape, torch.float32)
    bias = arith.const(em, 127.0, float32)

    def decode(region, value, code, dest):
        exponent = arith.uitofp(region, code, code.ty, float32)
        scale = math.exp2(region, arith.subf(region, exponent, bias))
        return arith.mulf(region, arith.extf(region, value, value.ty, float32), scale)

    result = linalg.generic(
        em, [(expanded, packed), scales], [(em.empty(shape, torch.float32), decoded)],
        [identity_map(rank), affine_map(rank, scale_axes), identity_map(rank)],
        linalg.iterator_types(rank), decode,
    )
    matrix = tensor_type([rows, k], torch.float32)
    return tensor.reshape(em, (result, decoded), groups, matrix), matrix


@lower(torch.ops.aten._scaled_mm.default, tensors=4, op_kind="scaled_mm")
def _scaled_mm(em, node, args):
    optional = ("bias", "scale_result", "out_dtype", "use_fast_accum")
    if (not 4 <= len(node.args) <= 8 or len(args) != 4
            or node.kwargs.keys() - set(optional[len(node.args) - 4:])
            or fx_arg(node, 4, "bias") is not None or fx_arg(node, 5, "scale_result") is not None
            or fx_arg(node, 6, "out_dtype") is not torch.bfloat16
            or fx_arg(node, 7, "use_fast_accum", False) is not False):
        raise UnsupportedOp("expected BF16 _scaled_mm without bias, result scale or fast accumulation")
    return fp8_gemm(em, *args, block=False)


def _block_gemm(em, node, args):
    if len(node.args) != 4 or node.kwargs or len(args) != 4:
        raise UnsupportedOp("expected four block GEMM operands")
    return fp8_gemm(em, *args, block=True)


BLOCK_GEMM = OpSpec(fn=_block_gemm, tensors=4, op_kind="fp8_gemm", semantics=lambda _: {"scales": "block"})


def fp8_gemm(em, a, b, sa, sb, *, block):
    """Apply block scales before contraction or tensor/row scales before BF16 rounding."""
    if (len(a[1]) != 2 or len(b[1]) != 2
            or any(em.dtype_of(x[0]) != torch.float8_e4m3fn for x in (a, b))):
        raise UnsupportedOp("expected two E4M3 matrices")
    M, K = a[1]
    N, inner = b[1] if block else b[1][::-1]
    if K != inner or min(M, N, K) <= 0:
        raise UnsupportedOp("incompatible FP8 matrix dimensions")
    scale_dtype = torch.uint8 if block else torch.float32
    if any(em.dtype_of(x[0]) != scale_dtype for x in (sa, sb)):
        raise UnsupportedOp("invalid FP8 scale dtype")
    if block:
        if K % 128 or N % 128 or sa[1] != [M, K // 128] or sb[1] != [N // 128, K // 128]:
            raise UnsupportedOp("expected UE8M0 scales [M,K/128] and [N/128,K/128]")
        mode = "block"
    elif sa[1] == sb[1] == []:
        mode = "tensor"
    elif sa[1] == [M, 1] and sb[1] == [1, N]:
        mode = "row"
    else:
        raise UnsupportedOp("expected scalar scales or [M,1] and [1,N]")
    a, b, sa, sb = [(v, tensor_type(dims, em.dtype_of(v))) for v, dims in (a, b, sa, sb)]
    shape = [M, N]
    accumulator_type = tensor_type(shape, torch.float32)
    result_type = tensor_type(shape, torch.bfloat16)
    zero = arith.const(em, 0.0, float32)
    initial = linalg.fill(em, zero, (em.empty(shape, torch.float32), accumulator_type))

    lhs_input, rhs_input = a, b
    if mode == "block":
        lhs_input = _decode_blocks(em, a, sa, M, K, weight=False)
        rhs_input = _decode_blocks(em, b, sb, N, K, weight=True)

    def accumulate(region, x, y, acc):
        if mode == "block":
            return arith.addf(region, acc, arith.mulf(region, x, y))
        lhs = arith.extf(region, x, x.ty, float32)
        rhs = arith.extf(region, y, y.ty, float32)
        return arith.addf(region, acc, arith.mulf(region, lhs, rhs))

    m, n, k = dim(0), dim(1), dim(2)
    product = linalg.generic(
        em,
        [lhs_input, rhs_input],
        [(initial, accumulator_type)],
        [affine_map(3, [m, k]), affine_map(3, [n, k] if block else [k, n]), affine_map(3, [m, n])],
        linalg.iterator_types(3, reduced_dims=(2,)),
        accumulate,
        attrs={"aic.tag": asm.string("fp8gemm:mm:0")},
    )

    def scale(region, value, *args):
        if mode != "block":
            left, right, _ = args
        if mode == "tensor":
            value = arith.mulf(region, value, arith.mulf(region, left, right))
        elif mode == "row":
            value = arith.mulf(region, arith.mulf(region, value, left), right)
        return arith.truncf(region, value, float32, bfloat16)

    scale_inputs, scale_maps = [], []
    if mode != "block":
        scale_inputs = [sa, sb]
        scale_maps = ([affine_map(2, [])] * 2 if mode == "tensor" else
                      [affine_map(2, [m, constant(0)]), affine_map(2, [constant(0), n])])
    result = linalg.generic(
        em,
        [(product, accumulator_type), *scale_inputs],
        [(em.empty(shape, torch.bfloat16), result_type)],
        [identity_map(2), *scale_maps, identity_map(2)],
        linalg.iterator_types(2),
        scale,
        attrs={"aic.tag": asm.string(f"fp8gemm:scale-{mode}:0")},
    )
    em.dt[result] = torch.bfloat16
    return result, shape
