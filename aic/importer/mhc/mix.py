"""Build Linalg statements for four-stream mixing kernels."""

import torch

from aic.core.dialects import arith, linalg, math, tensor
from aic.core.dialects.affine_map import affine_map, constant, dim, identity_map
from aic.core.dtypes import bfloat16, float32
from aic.core.ir import asm
from aic.core.ir.builder import Value

from ..common import UnsupportedOp, finite_fp32, float_literal, fx_arg, tensor_tuple, tensor_type
from ..registry import OpSpec, lower
from .compute import head_gate, mix_streams, sigmoid, weighted_sum


def _pointwise(em, args, shape, dtype, maps, tag, body):
    inputs = [(value, tensor_type(size, em.dtype_of(value))) for value, size in args]
    out = em.empty(shape, dtype)
    rank = len(shape)
    result = linalg.generic(
        em, inputs, [(out, tensor_type(shape, dtype))], [*maps, identity_map(rank)],
        linalg.iterator_types(rank), body, attrs={"aic.tag": asm.string(tag)},
    )
    em.dt[result] = dtype
    return result


@lower("sglang.aic_mhc_post.default", tensors=4, op_kind="mhc_post", fusion_only=True)
def _mhc_post(em, node, args):
    return emit_mhc_post(em, args)


def emit_mhc_post(em, args):
    if len(args) != 4:
        raise UnsupportedOp("mhc_post needs four tensor operands")
    (x, sx), (res, sr), (post, sp), (comb, sc) = args
    dts = [em.dtype_of(v) for v in (x, res, post, comb)]
    if (len(sx) != 2 or len(sr) != 3 or sx[0] != sr[0] or sx[1] != sr[2] or sp != [sr[0], sr[1], 1] or sc != [sr[0], sr[1], sr[1]]
            or dts != [torch.bfloat16, torch.bfloat16, torch.float32, torch.float32]):
        raise UnsupportedOp("mhc_post needs x [n, h] bf16, residual [n, hc, h] bf16, post [n, hc, 1] f32, comb [n, hc, hc] f32")
    streams = sr[1]
    if min(sr) <= 0:
        raise UnsupportedOp("mhc_post needs nonempty inputs")
    t, o, j = dim(0), dim(1), dim(2)
    maps = [affine_map(3, [t, j]), affine_map(3, [t, o, constant(0)])]
    maps.extend(affine_map(3, [t, constant(i), j]) for i in range(streams))
    maps.extend(affine_map(3, [t, constant(i), o]) for i in range(streams))
    operands = [args[0], args[2]] + [args[1]] * streams + [args[3]] * streams

    def mix(region, value, scale, *rest):
        layer = arith.extf(region, value, bfloat16, float32)
        rows = [arith.extf(region, row, bfloat16, float32) for row in rest[:streams]]
        return mix_streams(region, layer, scale, rows, rest[streams:-1])

    r = _pointwise(em, operands, sr, torch.bfloat16, maps, "mhcpost:0", mix)
    return r, list(sr)


def _mhc_pre_big_fuse(em, node, args):
    count = MHC_PRE_BIG_FUSE.tensors
    scalars = node.args[count:]
    if len(args) != count or len(scalars) != 7 or node.kwargs:
        raise UnsupportedOp("mhc_pre_big_fuse expects six tensors and seven positional constants")
    rms, pre, sink, mult, repeat, norm, fleet = scalars
    if type(fleet) is not bool or not all(finite_fp32(v) for v in (rms, pre, sink, mult, norm)):
        raise UnsupportedOp("invalid mhc_pre constants")
    # Each Sinkhorn iteration materializes two normalization stages in the IR.
    if type(repeat) is not int or not 1 <= repeat <= 64:
        raise UnsupportedOp("mhc_pre requires 1 to 64 Sinkhorn iterations")
    return emit_mhc_pre(em, args, scalars)


def _pre_config(rms, pre, sink, mult, repeat, norm, fleet):
    return (f"rms_eps={float(rms)!r},pre_eps={float(pre)!r},sink_eps={float(sink)!r},"
            f"post_mult={float(mult)!r},repeat={repeat},norm_eps={float(norm)!r},fleet={int(fleet)}")


def emit_mhc_pre(em, args, scalars):
    """Split reductions, four-stream gates, Sinkhorn and rounded RMS normalization."""
    gm, gs, scale, base, residual, weight = args
    if [em.dtype_of(v) for v, _ in args] != [torch.float32] * 4 + [torch.bfloat16] * 2:
        raise UnsupportedOp("mhc_pre requires four FP32 inputs and BF16 residual and weight")
    if len(residual[1]) != 3 or residual[1][1] != 4 or min(residual[1]) < 1:
        raise UnsupportedOp("mhc_pre expects residual [n, 4, h]")
    n, hc, h = residual[1]
    comb = hc * hc
    channels = 2 * hc + comb
    splits = gm[1]
    if (len(splits) != 3 or splits[0] < 1 or splits[1] != n or splits[2] < channels
            or gs[1] != splits[:2]):
        raise UnsupportedOp("incompatible mhc_pre GEMM outputs")
    if scale[1] != [3] or base[1] != [channels] or weight[1] != [h]:
        raise UnsupportedOp("incompatible mhc_pre scale, base or norm weight")

    rms, pre, sink, mult, repeat, norm, fleet = scalars
    zero, one, rms, pre, sink, mult, norm, size, width, log2e = (
        arith.const(em, float_literal(v)) for v in (0., 1., rms, pre, sink, mult, norm, hc * h, h, 1.4426950408889634)
    )
    t, j, k = map(dim, range(3))

    def accumulate(source, shape, axis, body):
        value, src = source
        ty = tensor_type(shape)
        init = linalg.fill(em, zero, (em.empty(shape, torch.float32), ty))
        rank = len(src)
        dest = affine_map(rank, [dim(i) for i in range(rank) if i != axis])
        out = linalg.generic(em, [(value, tensor_type(src, em.dtype_of(value)))], [(init, ty)],
                             [identity_map(rank), dest], linalg.iterator_types(rank, (axis,)), body)
        return out, shape

    def add(b, v, acc):
        return arith.addf(b, acc, v)

    sums = accumulate(gs, [n], 0, add)
    mixes = accumulate(gm, splits[1:], 0, add)

    def inverse(b, total, dest):
        q = arith.divf(b, total, size)
        if fleet:
            return arith.divf(b, one, arith.addf(b, math.sqrt(b, q), rms))
        return Value(math.rsqrt(b, arith.addf(b, q, rms)), float32)

    inv = _pointwise(em, [sums], [n], torch.float32, [identity_map(1)], "mhcpre:rms:" + _pre_config(*scalars), inverse)

    def section(source, start, length):
        value, shape = source
        result = shape[:-1] + [length]
        offsets = [0] * (len(shape) - 1) + [start]
        return tensor.extract_slice(em, (value, tensor_type(shape)), offsets, result, tensor_type(result)), result

    def project(index, start, length, role):
        operands = [section(mixes, start, length), (inv, [n]), scale, section(base, start, length)]
        maps = [identity_map(2), affine_map(2, [t]), affine_map(2, [constant(index)]), affine_map(2, [j])]

        def transform(b, value, factor, scale, bias, dest):
            z = arith.addf(b, arith.mulf(b, arith.mulf(b, value, factor), scale), bias)
            if role == "logits":
                return z
            gate = sigmoid(b, z, one)
            return arith.addf(b, gate, pre) if role == "pre" else arith.mulf(b, gate, mult)

        return _pointwise(em, operands, [n, length], torch.float32, maps, "mhcpre:" + role, transform)

    gates = project(0, 0, hc, "pre")
    rp = project(1, hc, hc, "post")
    logits = project(2, 2 * hc, comb, "logits")
    matrix = [n, hc, hc]
    cm = tensor.reshape(em, (logits, tensor_type([n, comb])), [[0], [1, 2]], tensor_type(matrix), output_shape=matrix)

    def across(value, rows, role, fn):
        maps = [identity_map(3)]
        for i in range(hc):
            axes = [t, j, constant(i)] if rows else [t, constant(i), k]
            maps.append(affine_map(3, axes))
        return _pointwise(em, [(value, matrix)] * (hc + 1), matrix, torch.float32, maps, "mhcpre:" + role, fn)

    def exponential(b, v, a0, a1, a2, a3, dest):
        peak = arith.maximumf(b, arith.maximumf(b, a0, a1), arith.maximumf(b, a2, a3))
        delta = arith.subf(b, v, peak)
        e = math.exp2(b, arith.mulf(b, delta, log2e)) if fleet else math.exp(b, delta)
        return Value(e, float32)

    def normalize(b, v, a0, a1, a2, a3, dest):
        total = arith.addf(b, arith.addf(b, a0, a1), arith.addf(b, a2, a3))
        if initial:
            return arith.addf(b, arith.divf(b, v, total), sink)
        return arith.divf(b, v, arith.addf(b, total, sink))

    cm = across(cm, True, "exp", exponential)
    for step in range(2 * repeat):
        initial = step == 0
        cm = across(cm, step % 2 == 0, "normalize", normalize)
    flat = tensor.reshape(em, (cm, tensor_type(matrix)), [[0], [1, 2]], tensor_type([n, comb]))
    rc = _pointwise(em, [(flat, [n, comb])], [n, comb], torch.float32, [identity_map(2)],
                    "mhcpre:comb", lambda b, value, dest: value)

    def mix(b, *values):
        rows = [arith.extf(b, v, bfloat16, float32) for v in values[hc:2 * hc]]
        return weighted_sum(b, values[:hc], rows, initial=zero)

    maps = [affine_map(2, [t, constant(i)]) for i in range(hc)]
    maps.extend(affine_map(2, [t, constant(i), j]) for i in range(hc))
    ol = _pointwise(em, [(gates, [n, hc])] * hc + [residual] * hc, [n, h], torch.bfloat16, maps, "mhcpre:mix", mix)

    def square(b, v, acc):
        x = arith.extf(b, v, bfloat16, float32)
        return Value(math.fma(b, x, x, acc), float32)

    def output(b, v, ss, weight, dest):
        inv = math.rsqrt(b, arith.addf(b, arith.divf(b, ss, width), norm))
        value = arith.mulf(b, arith.extf(b, v, bfloat16, float32), inv)
        return arith.truncf(b, arith.mulf(b, value, arith.extf(b, weight, bfloat16, float32)), float32, bfloat16)

    squares = accumulate((ol, [n, h]), [n], 1, square)
    rl = _pointwise(em, [(ol, [n, h]), squares, weight], [n, h], torch.bfloat16,
                    [identity_map(2), affine_map(2, [t]), affine_map(2, [j])], "mhcpre:li", output)
    return tensor_tuple((rp, [n, hc]), (rc, [n, comb]), (rl, [n, h]))


def _head_eps(node):
    return {key: str(float(fx_arg(node, i, key))) for i, key in enumerate(("norm_eps", "hc_eps"), 4)}


@lower("sglang.aic_fused_hc_head.default", tensors=4, op_kind="mhc_head", semantics=_head_eps, fusion_only=True)
def _mhc_head(em, node, args):
    scalars = (fx_arg(node, 4, "norm_eps"), fx_arg(node, 5, "hc_eps"))
    if len(node.args) + len(node.kwargs) != 6 or any(type(v) not in (int, float) for v in scalars):
        raise UnsupportedOp("mhc_head scalar parameters must be constants")
    return emit_mhc_head(em, args, scalars)


def emit_mhc_head(em, args, scalars):
    """mhc_head: FP32 row norm and projection followed by four sigmoid gates."""
    if len(args) != 4:
        raise UnsupportedOp("mhc_head needs four tensor operands")
    (x, sx), (fn, sfn), (sc, ssc), (bs, sbs) = args
    dts = [em.dtype_of(v) for v in (x, fn, sc, bs)]
    if len(sx) != 3 or sx[1] != 4 or sfn != [4, 4 * sx[2]] or ssc != [1] or sbs != [4] or dts != [torch.bfloat16] + [torch.float32] * 3:
        raise UnsupportedOp("mhc_head operands: x [T, 4, h] bf16, hc_fn [4, 4 h] f32, scale [1] f32, base [4] f32")
    tokens, _, hidden = sx
    if min(sx) < 1 or not all(finite_fp32(v) for v in scalars):
        raise UnsupportedOp("mhc_head requires nonempty streams and finite constants")
    dots, sums = _head_reductions(em, x, sx, fn, sfn)
    norm_eps, hc_eps = [arith.const(em, float_literal(v)) for v in scalars]
    count, one = arith.const(em, float(4 * hidden)), arith.const(em, 1.0)
    t, o = dim(0), dim(1)
    maps = [identity_map(2), affine_map(2, [t]), affine_map(2, [constant(0)]), affine_map(2, [o])]
    tag = f"hchead:norm_eps={float(scalars[0])!r},hc_eps={float(scalars[1])!r}"
    gates = _pointwise(em, [dots, sums, args[2], args[3]], [tokens, 4], torch.float32, maps, tag,
                       lambda b, dot, ss, scale, base, dest:
                       head_gate(b, dot, ss, scale, base, count, norm_eps, hc_eps, one))

    def mix(b, *values):
        rows = [arith.extf(b, v, bfloat16, float32) for v in values[4:8]]
        return weighted_sum(b, values[:4], rows)

    maps = [affine_map(2, [t, constant(i)]) for i in range(4)]
    maps.extend(affine_map(2, [t, constant(i), o]) for i in range(4))
    operands = [(gates, [tokens, 4])] * 4 + [args[0]] * 4
    result = _pointwise(em, operands, [tokens, hidden], torch.bfloat16, maps, "hchead:mix", mix)
    return result, [tokens, hidden]


def _head_reductions(em, x, sx, fn, sfn):
    tokens, _, hidden = sx
    zero = arith.const(em, 0.)
    source = x, tensor_type(sx, torch.bfloat16)
    weight_shape = [4, 4, hidden]
    weights = tensor.reshape(em, (fn, tensor_type(sfn)), [[0], [1, 2]],
                             tensor_type(weight_shape), output_shape=weight_shape)

    def reduce(shape, inputs, maps, body):
        ty = tensor_type(shape)
        initial = linalg.fill(em, zero, (em.empty(shape, torch.float32), ty))
        rank = len(shape) + 2
        result = linalg.generic(em, inputs, [(initial, ty)], maps,
                                linalg.iterator_types(rank, (rank - 2, rank - 1)), body)
        em.dt[result] = torch.float32
        return result, shape

    def square(b, value, acc):
        v = arith.extf(b, value, bfloat16, float32)
        return Value(math.fma(b, v, v, acc), float32)

    def project(b, value, weight, acc):
        return Value(math.fma(b, weight, arith.extf(b, value, bfloat16, float32), acc), float32)

    t, o, s, j = map(dim, range(4))
    sums = reduce([tokens], [source], [identity_map(3), affine_map(3, [t])], square)
    dots = reduce([tokens, 4], [source, (weights, tensor_type(weight_shape))],
                  [affine_map(4, axes) for axes in ([t, s, j], [o, s, j], [t, o])], project)
    return dots, sums


MHC_POST = OpSpec(_mhc_post, tensors=4, op_kind="mhc_post")
MHC_PRE_BIG_FUSE = OpSpec(_mhc_pre_big_fuse, tensors=6, op_kind="mhc_pre_big_fuse")
MHC_HEAD = OpSpec(_mhc_head, tensors=4, op_kind="mhc_head", semantics=_head_eps)
