"""Rowwise and grouped FP8 quantization, plus cross-head postmix."""

import torch

from aic.core.dialects import arith, linalg, math, tensor
from aic.core.dialects.affine_map import affine_map, constant, dim, identity_map
from aic.core.dtypes import bfloat16, float8_e4m3fn, float32, int8, int32
from aic.core.ir import asm
from aic.core.ir.builder import Value
from aic.problems.group_quant import scale_strides

from .common import HALF_DTYPES, UnsupportedOp, bf16_matrix, check_rows, element_type, finite_fp32, float_literal, fx_arg, tensor_tuple, tensor_type
from .compute import pointwise, reduction
from .registry import OpSpec, lower


def quantize_mx(em, operand, *, divide=False, ignore_nan=False, exponent_fn=None):
    """Quantize BF16 groups. An optional exponent_fn(builder, peak) returns an FP32 exponent."""
    src, shape = operand
    rows, width = bf16_matrix(em, operand)
    if width % 32:
        raise UnsupportedOp("expected whole MX groups")
    groups = [rows, width // 32]
    tiled = groups + [32]
    magnitude, _ = pointwise(em, math.absf, operand)
    split = tensor.reshape(em, (magnitude, tensor_type(shape)), [[0], [1, 2]],
                           tensor_type(tiled), output_shape=tiled)
    peaks = reduction(em, arith.maxnumf if ignore_nan else arith.maximumf, (split, tiled), [-1])

    def default_exponent(r, peak):
        v = arith.maxnumf(r, peak, arith.const(r, float_literal(1e-10)))
        ratio = (arith.divf(r, v, arith.const(r, 448.)) if divide or width == 1024 else
                 arith.mulf(r, v, arith.const(r, float_literal(1 / 448))))
        e = arith.addf(r, math.ceil(r, math.log2(r, ratio)), arith.const(r, 127.))
        return arith.minnumf(r, arith.maxnumf(r, e, arith.const(r, 0.)), arith.const(r, 254.))

    exponent = default_exponent if exponent_fn is None else exponent_fn
    exp, _ = pointwise(em, exponent, peaks)
    scale = exp, tensor_type(groups)

    def encode(r, x, _):
        e = tensor.extract(r, scale, [linalg.index(r, 0), arith.divui(r, linalg.index(r, 1), 32)])
        inv = math.exp2(r, arith.subf(r, arith.const(r, 127.), e))
        y = arith.mulf(r, arith.extf(r, x, bfloat16, float32), inv)
        y = arith.minnumf(r, arith.maxnumf(r, y, arith.const(r, -448.)), arith.const(r, 448.))
        return arith.truncf(r, y, float32, float8_e4m3fn)

    def output(inputs, sizes, dtype, maps, body):
        dest = em.empty(sizes, dtype), tensor_type(sizes, dtype)
        v = linalg.generic(em, inputs, [dest], [*maps, identity_map(2)], linalg.iterator_types(2), body)
        em.dt[v] = dtype
        return v, sizes

    codes = output([(src, tensor_type(shape, torch.bfloat16))], shape, torch.float8_e4m3fn,
                   [identity_map(2)], encode)
    sf = output([scale], groups, torch.uint8, [identity_map(2)],
                lambda r, e, _: arith.trunci(r, arith.fptoui(r, e, float32, int32), int32, int8))
    return codes, sf


def _group_quant(em, node, args):
    (a, sa) = args[0]
    if len(sa) != 2 or em.dtype_of(a) is not torch.bfloat16 or sa[1] % 512:
        raise UnsupportedOp("group_quant_ue8m0 needs a bf16 [T, K] input with K % 512 == 0")
    if min(sa) <= 0:
        raise UnsupportedOp("empty group quantization")
    return _quantize_groups(em, a, sa, "gquant", 0)


def _quantize_groups(em, a, sa, name, heads):
    rank = len(sa)
    words = [*sa[:-1], sa[-1] // 512]
    groups = [*words, 4]
    tiles = [*groups, 128]
    f32, i32 = torch.float32, torch.int32

    def operand(value, shape, dtype):
        return value, tensor_type(shape, dtype)

    def stage(inputs, shape, dtype, maps, body, *, init=None, tag=None):
        rank = len(shape)
        dest = operand(em.empty(shape, dtype), shape, dtype)
        if init is not None:
            dest = operand(linalg.fill(em, arith.const(em, init, element_type(dtype)), dest), shape, dtype)
        loops = rank + int(init is not None)
        result = linalg.generic(
            em, inputs, [dest], [*maps, affine_map(loops, [dim(i) for i in range(rank)])],
            linalg.iterator_types(loops, [rank] if init is not None else []), body,
            attrs={"aic.tag": asm.string(tag)} if tag else None,
        )
        em.dt[result] = dtype
        return operand(result, shape, dtype)

    source = operand(a, sa, torch.bfloat16)
    magnitude = stage([source], sa, f32, [identity_map(rank)],
                      lambda r, x, _: Value(math.absf(r, arith.extf(r, x, bfloat16, float32)), float32))
    axes = [[i] for i in range(rank - 1)] + [[rank - 1, rank, rank + 1]]
    tiled = tensor.reshape(em, magnitude, axes, tensor_type(tiles), output_shape=tiles)
    maxima = stage([operand(tiled, tiles, f32)], groups, f32, [identity_map(rank + 2)],
                   lambda r, x, acc: arith.maxnumf(r, acc, x), init=0.0)

    def exponent(r, maximum, _):
        floored = arith.maxnumf(r, maximum, arith.const(r, float_literal(1e-10)))
        raw = arith.mulf(r, floored, arith.const(r, float_literal(1 / 448)))
        bits = arith.bitcast(r, raw, float32, int32)
        return arith.shrui(r, arith.addi(r, bits, 0x7FFFFF), 23)

    def inverse(r, exp, _):
        return arith.bitcast(r, arith.shli(r, arith.subi(r, 254, exp), 23), int32, float32)

    def encode(r, x, scale, _):
        y = arith.mulf(r, arith.extf(r, x, bfloat16, float32), scale)
        y = arith.minnumf(r, y, arith.const(r, 448.0))
        y = arith.maxnumf(r, y, arith.const(r, -448.0))
        return arith.truncf(r, y, float32, float8_e4m3fn)

    def pack(r, exp, acc):
        shift = arith.muli(r, arith.cast(r, linalg.index(r, rank), int32), 8)
        return arith.ori(r, acc, arith.shli(r, arith.andi(r, exp, 255), shift))

    exps = stage([maxima], groups, i32, [identity_map(rank + 1)], exponent)
    factors = stage([exps], tiles, f32, [affine_map(rank + 2, [dim(i) for i in range(rank + 1)])], inverse)
    flat = tensor.reshape(em, factors, axes, tensor_type(sa))
    codes, _ = stage([source, operand(flat, sa, f32)], sa, torch.float8_e4m3fn,
                     [identity_map(rank)] * 2, encode, tag=f"{name}:q:{heads}")
    scales, _ = stage([exps], words, i32, [identity_map(rank + 1)], pack, init=0, tag=f"{name}:s:{heads}")
    _, pitch = scale_strides(sa[0])
    em.output_strides[scales] = (1, pitch) if rank == 2 else (1, words[-1] * pitch, pitch)
    return tensor_tuple((codes, sa), (scales, words))


def postmix_quant(em, args, nh, *, rope):
    from .rope import emit_rope

    (a, sa), (m, sm) = args[0], args[1]
    if (len(sa) != 3 or em.dtype_of(a) is not torch.bfloat16 or em.dtype_of(m) is not torch.bfloat16 or type(nh) is not int or nh <= 0 or min(sa) <= 0
            or sm != [nh, nh] or sa[2] % 512 or nh % sa[1] or (sa[2] * sa[1]) % (128 * nh)):
        raise UnsupportedOp("postmix_quant needs x [T, G, D] bf16 with D % 512 == 0, a [nh, nh] bf16 mix and constant num_heads")
    T, G, D = sa
    shape = [T, nh, G * D // nh]
    name = "pmrquant" if rope else "pmquant"
    axes = [[0], [1, 2]]

    def regroup(value, src, dst):
        flat = tensor_type([T, G * D], torch.bfloat16)
        collapsed = tensor.reshape(em, (value, tensor_type(src, torch.bfloat16)), axes, flat)
        result = tensor.reshape(em, (collapsed, flat), axes, tensor_type(dst, torch.bfloat16), output_shape=dst)
        em.dt[result] = torch.bfloat16
        return result

    x = regroup(a, sa, shape)
    if rope:
        x, _ = emit_rope(em, [(x, shape), *args[2:]], inverse=True, tail_tag="pmrquant:inverse")

    def contract(r, weight, value, acc):
        w = arith.extf(r, weight, bfloat16, float32)
        v = arith.extf(r, value, bfloat16, float32)
        return arith.addf(r, acc, arith.mulf(r, w, v))

    dest = linalg.fill(em, arith.const(em, 0.0), (em.empty(shape, torch.float32), tensor_type(shape)))
    t, h, col, k = map(dim, range(4))
    mixed = linalg.generic(
        em, [(m, tensor_type(sm, torch.bfloat16)), (x, tensor_type(shape, torch.bfloat16))],
        [(dest, tensor_type(shape))],
        [affine_map(4, [h, k]), affine_map(4, [t, k, col]), affine_map(4, [t, h, col])],
        linalg.iterator_types(4, [3]), contract, attrs={"aic.tag": asm.string(f"{name}:mix:{nh}")},
    )
    rounded = linalg.generic(
        em, [(mixed, tensor_type(shape))], [(em.empty(shape, torch.bfloat16), tensor_type(shape, torch.bfloat16))],
        [identity_map(3)] * 2, linalg.iterator_types(3),
        lambda r, v, _: arith.truncf(r, v, float32, bfloat16),
    )
    return _quantize_groups(em, regroup(rounded, shape, sa), sa, name, nh)


def _postmix_quant(em, node, args):
    if len(args) != 2 or len(node.args) > 3 or node.kwargs.keys() - {"num_heads"}:
        raise UnsupportedOp("expected two tensors and a static postmix head count")
    # The framework can return floating scales. Only import the packed ABI.
    # Meta replay reconstructs that ABI without executing a framework call.
    if str(node.target) in ("sglang.aic_postmix_quant", "sglang.aic_postmix_quant.default"):
        outputs = node.meta.get("val", node.meta.get("example_value"))
        if outputs is not None or em.device.type != "meta":
            if (em.device.type not in ("cuda", "meta") or not isinstance(outputs, (tuple, list)) or len(outputs) != 2
                    or getattr(outputs[0], "dtype", None) != torch.float8_e4m3fn
                    or getattr(outputs[1], "dtype", None) != torch.int32):
                raise UnsupportedOp("SGLang postmix requires packed scales")
    return postmix_quant(em, args, fx_arg(node, 2, "num_heads"), rope=False)


def _postmix_rope_quant(em, node, args):
    if len(node.args) != 5 or node.kwargs or len(args) != 4:
        raise UnsupportedOp("expected four postmix RoPE tensors and a static head count")
    return postmix_quant(em, args, node.args[2], rope=True)


@torch.compiler.allow_in_graph
def rowwise_fp8_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Tensor/scalar division may multiply by a rounded reciprocal. Round the quotient once.
    scale = (x.abs().amax(-1).clamp_min(1e-4).double() / 448).float()
    codes = (x * scale.double().reciprocal().float()[..., None]).clamp(-448, 448)
    return codes.to(torch.float8_e4m3fn), scale


@torch.compiler.allow_in_graph
def weighted_rowwise_fp8_quant(x: torch.Tensor, weight: torch.Tensor, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    if torch.broadcast_shapes(x.shape[:-1], weight.shape) != x.shape[:-1]:
        raise ValueError("weight must broadcast to the existing rows")
    codes, scales = rowwise_fp8_quant(x)
    return codes, (scales * (weight.float() * scale)).unsqueeze(-1)


@lower(rowwise_fp8_quant, op_kind="rowwise_fp8_quant",
       semantics=lambda n: {"axis": "-1", "format": "e4m3fn"})
def _rowwise_fp8_quant(em, node, args):
    return tensor_tuple(*_quantize(em, args[0]))


def _quantize(em, x):
    shape = check_rows(em, x)
    rank = len(shape)
    maximum = reduction(em, arith.maximumf, pointwise(em, math.absf, x), [rank - 1])

    def scale(r, m):
        return arith.divf(r, arith.maxnumf(r, m, arith.const(r, "0x38D1B717")), arith.const(r, 448.0))

    def encode(r, v, s, dest):
        y = arith.mulf(r, v, arith.divf(r, arith.const(r, 1.0), s))
        y = arith.minnumf(r, y, arith.const(r, 448.0))
        y = arith.maxnumf(r, y, arith.const(r, -448.0))
        return arith.truncf(r, y, float32, float8_e4m3fn)

    scales = pointwise(em, scale, maximum)
    dt = torch.float8_e4m3fn
    codes = linalg.generic(
        em, [(x[0], tensor_type(shape)), (scales[0], tensor_type(scales[1]))],
        [(em.empty(shape, dt), tensor_type(shape, dt))],
        [identity_map(rank), affine_map(rank, [dim(i) for i in range(rank - 1)]), identity_map(rank)],
        linalg.iterator_types(rank), encode,
    )
    em.dt[codes] = dt
    return (codes, shape), scales


@lower(weighted_rowwise_fp8_quant, tensors=2, op_kind="weighted_rowwise_fp8_quant",
       semantics=lambda n: {"axis": "-1", "format": "e4m3fn", "factor": str(fx_arg(n, 2, "scale"))})
def _weighted_quant(em, node, args):
    return weighted_quant(em, *args, fx_arg(node, 2, "scale"))


def weighted_quant(em, x, weights, factor):
    weight, heads = weights
    rows = x[1][:-1]
    rank = len(rows)
    offset = rank - len(heads)
    dtype = em.dtype_of(weight)
    if (offset < 0 or any(size not in (1, rows[i]) for i, size in enumerate(heads, offset))
            or dtype not in (torch.float32, *HALF_DTYPES) or not finite_fp32(factor)):
        raise UnsupportedOp("expected weights broadcastable to the row shape and a finite FP32 scale")
    codes, (scales, _) = _quantize(em, x)
    shape = [*rows, 1]
    gate = affine_map(rank, [constant(0) if size == 1 and rows[i] != 1 else dim(i)
                             for i, size in enumerate(heads, offset)])
    output = affine_map(rank, [*(dim(i) for i in range(rank)), constant(0)])

    def apply(r, scale, w, dest):
        wf = w if dtype == torch.float32 else arith.extf(r, w, element_type(dtype), float32)
        return arith.mulf(r, scale, arith.mulf(r, wf, arith.const(r, float_literal(factor))))

    weights = linalg.generic(
        em, [(scales, tensor_type(rows)), (weight, tensor_type(heads, dtype))],
        [(em.empty(shape, torch.float32), tensor_type(shape))],
        [identity_map(rank), gate, output],
        linalg.iterator_types(rank), apply, attrs={"aic.scalar": f"{factor:.17e} : f64"},
    )
    return tensor_tuple(codes, (weights, shape))


GROUP_QUANT_UE8M0 = OpSpec(_group_quant)
POSTMIX_QUANT = OpSpec(_postmix_quant, tensors=2, op_kind="postmix_quant")
POSTMIX_ROPE_QUANT = OpSpec(_postmix_rope_quant, tensors=2, op_kind="postmix_rope_quant")

POSTMIX_QUANT.register("sglang.aic_postmix_quant.default")
