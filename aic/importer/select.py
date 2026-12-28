"""Split-feature routing with stable expert ranks and optional normalization."""

import torch

from aic.core.dialects import arith, linalg, math, tensor
from aic.core.dialects.affine_map import affine_map, constant, dim, identity_map
from aic.core.dtypes import float32, int32, index, int1
from aic.core.ir import asm

from .common import UnsupportedOp, fx_arg, tensor_tuple, tensor_type
from .registry import OpSpec


def _split_topk(em, node, args):
    if len(args) != 4 or len(node.args) > 6 or node.kwargs.keys() - {"topk", "renormalize"}:
        raise UnsupportedOp("expected four routing tensors and two static parameters")
    return emit_split_topk(em, args, fx_arg(node, 4, "topk"), fx_arg(node, 5, "renormalize"))


def emit_split_topk(em, args, k, renorm):
    (lg, sl), (bs, sb), (sc, ssc), (pd, sp) = args[0], args[1], args[2], args[3]
    if (len(sl) != 2 or sl[1] % 2 or em.dtype_of(lg) not in (torch.bfloat16, torch.float32)
            or sb != [sl[1] // 2] or ssc != sb or sp != [1] or em.dtype_of(bs) is not torch.float32 or em.dtype_of(sc) is not torch.float32
            or em.dtype_of(pd) is not torch.int32):
        raise UnsupportedOp("split_topk: logits [T, 2 E] bf16 / float32, bias and scale [E] float32, num_token_non_padded [1] int32, constant topk and renormalize")
    T, E = sl[0], sl[1] // 2
    if type(k) is not int or not 1 <= k <= E or type(renorm) is not bool or T <= 0:
        raise UnsupportedOp("split_topk requires a nonempty batch and 1 <= k <= experts")
    return tensor_tuple(*routing(em, args[:4], k, renorm))


def routing(em, inputs, k, renorm):
    """Count strictly preferred experts, then invert the first k ranks."""
    logits, bias, scale, valid = inputs
    tokens, width = logits[1]
    experts = width // 2
    full, selected = [tokens, experts], [tokens, k]

    def typed(arg):
        value, shape = arg
        return value, tensor_type(shape, em.dtype_of(value))

    def stage(role, shape, dtype, operands, maps, body, reduce=False):
        dest = em.empty(shape, dtype)
        ty = tensor_type(shape, dtype)
        rank = len(shape) + int(reduce)
        if reduce:
            zero = arith.const(em, 0 if dtype == torch.int32 else 0.0, int32 if dtype == torch.int32 else float32)
            dest = linalg.fill(em, zero, (dest, ty))
        output = affine_map(rank, [dim(i) for i in range(len(shape))])
        value = linalg.generic(
            em, [typed(arg) for arg in operands], [(dest, ty)], [*maps, output],
            linalg.iterator_types(rank, [rank - 1] if reduce else []), body,
            attrs={"aic.tag": asm.string(f"topk:{role}")},
        )
        em.dt[value] = dtype
        return value, shape

    def score(b, dest):
        row, col = linalg.index(b, 0), linalg.index(b, 1)
        one = arith.const(b, 1.0)
        log2e = arith.const(b, 1.4426950408889634)

        def sigmoid(i):
            x = tensor.extract(b, typed(logits), [row, i])
            if x.ty != float32:
                x = arith.extf(b, x, x.ty, float32)
            power = arith.mulf(b, arith.negf(b, x), log2e)
            return arith.divf(b, one, arith.addf(b, math.exp2(b, power), one))

        return arith.addf(b, sigmoid(col), sigmoid(arith.addi(b, col, experts, index)))

    matrix = identity_map(2)
    column = affine_map(2, [dim(1)])
    scores = stage("scores", full, torch.float32, [], [], score)
    choices = stage("choice", full, torch.float32, [scores, bias], [matrix, column],
                    lambda b, x, offset, dest: arith.addf(b, x, offset))

    def rank(b, x, other, acc):
        larger = arith.cmpf(b, arith.FCmp.OGT, other, x, float32)
        equal = arith.cmpf(b, arith.FCmp.OEQ, other, x, float32)
        earlier = arith.cmpi(b, arith.ICmp.ULT, linalg.index(b, 2), linalg.index(b, 1), index)
        preferred = arith.ori(b, larger, arith.andi(b, equal, earlier, int1), int1)
        return arith.addi(b, acc, arith.extui(b, preferred, int1, int32))

    def invert(b, position, acc):
        wanted = arith.cast(b, linalg.index(b, 1), int32)
        expert = arith.cast(b, linalg.index(b, 2), int32)
        hit = arith.cmpi(b, arith.ICmp.EQ, position, wanted)
        return arith.addi(b, acc, arith.select(b, hit, expert, arith.const(b, 0, int32), int32))

    other = affine_map(3, [dim(0), dim(2)])
    ranks = stage("rank", full, torch.int32, [choices, choices],
                  [affine_map(3, [dim(0), dim(1)]), other], rank, reduce=True)
    winners = stage("winner", selected, torch.int32, [ranks], [other], invert, reduce=True)

    def gather(b, expert, dest):
        return tensor.extract(b, typed(scores), [linalg.index(b, 0), arith.cast(b, expert, index)])

    weights = stage("gather", selected, torch.float32, [winners], [matrix], gather)
    if renorm:
        def normalize(b, weight, total, dest):
            nonzero = arith.cmpf(b, arith.FCmp.UNE, total, arith.const(b, 0.0), float32)
            return arith.divf(b, weight, arith.select(b, nonzero, total, arith.const(b, 1.0), float32))

        sums = stage("sum", [tokens], torch.float32, [weights], [matrix],
                     lambda b, x, acc: arith.addf(b, acc, x), reduce=True)
        weights = stage("normalize", selected, torch.float32, [weights, sums],
                        [matrix, affine_map(2, [dim(0)])], normalize)

    def rescale(b, weight, expert, dest):
        factor = tensor.extract(b, typed(scale), [arith.cast(b, expert, index)])
        return arith.mulf(b, weight, factor)

    def mask(b, expert, count, dest):
        row = arith.cast(b, linalg.index(b, 0), int32)
        active = arith.cmpi(b, arith.ICmp.SLT, row, count)
        return arith.select(b, active, expert, arith.const(b, -1, int32), int32)

    weights = stage("weights", selected, torch.float32, [weights, winners], [matrix, matrix], rescale)
    ids = stage("ids", selected, torch.int32, [winners, valid], [matrix, affine_map(2, [constant(0)])], mask)
    return weights, ids, scores


SPLIT_TOPK = OpSpec(_split_topk, tensors=4, op_kind="split_topk")
