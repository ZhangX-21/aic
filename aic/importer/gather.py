"""Gather ops: aten.embedding (rows of a weight table selected by integer ids).

The model expands the embedding to the hc streams right away (`mhc_expand`: unsqueeze(1).expand(-1, 4, -1).contiguous()). unsqueeze, expand and clone
are lowered here only when their operand is such an embedding result (tags embed:u, embed:e<R>, embed:c; each a copy statement), so that the template
can write the R copies from the row it has just loaded; on any other operand they raise UnsupportedOp as before (the graph falls back to eager).
"""

import torch

from aic.core.dialects import arith, linalg, tensor
from aic.core.dialects.affine_map import affine_map, constant, dim, identity_map
from aic.core.dtypes import index
from aic.core.ir import asm

from .common import UnsupportedOp, fx_arg, tensor_type
from .registry import lower


@lower(torch.ops.aten.embedding.default, tensors=2, op_kind="embedding", family="gather")
def _embedding(em, node, args):
    if (len(node.args) > 5 or fx_arg(node, 2, "padding_idx", -1) != -1
            or fx_arg(node, 3, "scale_grad_by_freq", False) is not False
            or fx_arg(node, 4, "sparse", False) is not False):
        raise UnsupportedOp("unsupported embedding options")
    return embedding(em, *args)


def embedding(em, weight, indices):
    (w, sw), (ids, si) = weight, indices
    if (
        len(sw) != 2
        or len(si) != 1
        or em.dtype_of(w) is not torch.bfloat16
        or em.dtype_of(ids) is not torch.int64
        or min(sw) <= 0
        or si[0] <= 0
    ):
        raise UnsupportedOp(
            "embedding needs a bf16 [V, K] table with positive dimensions, int64 ids [T], no padding_idx / scale_grad_by_freq / sparse"
        )
    T, K = si[0], sw[1]
    out = em.empty([T, K], torch.bfloat16)
    table = w, tensor_type(sw, torch.bfloat16)

    def lookup(region, token_id, dest):
        row = arith.index_cast(region, token_id, token_id.ty, index)
        col = linalg.index(region, 1)
        return tensor.extract(region, table, [row, col])

    r = linalg.generic(
        em,
        [(ids, tensor_type(si, torch.int64))],
        [(out, tensor_type([T, K], torch.bfloat16))],
        [affine_map(2, [dim(0)]), identity_map(2)],
        linalg.iterator_types(2),
        lookup,
        attrs={"aic.tag": asm.string("embed:0")},
    )
    em.dt[r] = torch.bfloat16
    return r, [T, K]


def _copy(em, a, sa, out_shape, in_exprs, tag):
    """one tagged copy statement a (read through the affine expressions in_exprs) -> out_shape"""
    ndim = len(out_shape)
    out = em.empty(out_shape, torch.bfloat16)
    r = linalg.generic(
        em,
        [(a, tensor_type(sa, torch.bfloat16))],
        [(out, tensor_type(out_shape, torch.bfloat16))],
        [affine_map(ndim, in_exprs), identity_map(ndim)],
        linalg.iterator_types(ndim),
        lambda region, value, dest: value,
        attrs={"aic.tag": asm.string(tag)},
    )
    em.dt[r] = torch.bfloat16
    return r, list(out_shape)


def _embedding_view(node):
    """A shared overload can also be an ordinary alias outside this chain."""
    source = fx_arg(node, 0, "self")
    while isinstance(source, torch.fx.Node) and source.target in (
        torch.ops.aten.unsqueeze.default, torch.ops.aten.expand.default, torch.ops.aten.clone.default,
    ):
        source = fx_arg(source, 0, "self")
    return isinstance(source, torch.fx.Node) and source.target == torch.ops.aten.embedding.default


def _chain_operand(em, node, args, what):
    (a, sa) = args[0]
    if not _embedding_view(node) or em.dtype_of(a) is not torch.bfloat16:
        raise UnsupportedOp(f"{what} is lowered only on an embedding result")
    return a, sa


@lower(torch.ops.aten.unsqueeze.default, op_kind="embedding_unsqueeze", family="transform", region_if=_embedding_view)
def _unsqueeze(em, node, args):
    if not _embedding_view(node):
        from .view import alias_result

        return alias_result(em, args[0], node.meta.get("val"))  # an ordinary value: a reshape view
    a, sa = _chain_operand(em, node, args, "unsqueeze")
    axis = fx_arg(node, 1, "dim")
    if len(sa) != 2 or type(axis) is not int or axis not in (1, -2):
        raise UnsupportedOp("unsqueeze of an embedding: [T, K] -> [T, 1, K] only")
    return _copy(em, a, sa, [sa[0], 1, sa[1]], [dim(0), dim(2)], "embed:u")


@lower(torch.ops.aten.expand.default, op_kind="embedding_expand", family="transform", region_if=_embedding_view)
def _expand(em, node, args):
    a, sa = _chain_operand(em, node, args, "expand")
    sizes = fx_arg(node, 1, "size")
    if (len(sa) != 3 or not isinstance(sizes, (tuple, list)) or len(sizes) != 3
            or any(type(n) is not int for n in sizes)):
        raise UnsupportedOp("embedding expansion requires rank-three input and target")
    sizes = [old if new == -1 else new for old, new in zip(sa, sizes, strict=True)]
    if (
        sa[1] != 1
        or sizes[0] != sa[0]
        or sizes[2] != sa[2]
        or sizes[1] < 1
    ):
        raise UnsupportedOp("expand of an embedding: [T, 1, K] -> [T, R, K] only")
    return _copy(em, a, sa, sizes, [dim(0), constant(0), dim(2)], f"embed:e{sizes[1]}")


@lower(torch.ops.aten.clone.default, op_kind="embedding_clone", family="transform", region_if=_embedding_view)
def _clone(em, node, args):
    (a0, sa0) = args[0]
    if not _embedding_view(node):
        # The graph is functional (nothing mutates a value in place), so the copy of an ordinary value is the value itself.
        return a0, list(sa0)
    a, sa = _chain_operand(em, node, args, "clone")
    if len(sa) != 3 or node.kwargs.get("memory_format") not in (
        None,
        torch.contiguous_format,
        torch.preserve_format,
    ):
        raise UnsupportedOp("clone of an embedding: contiguous [T, R, K] only")
    return _copy(em, a, sa, sa, [dim(0), dim(1), dim(2)], "embed:c")
