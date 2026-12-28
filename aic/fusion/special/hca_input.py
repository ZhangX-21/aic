"""Specialize only complete HCA calls, including their final stores."""
import torch
from mlir import ir

from aic.importer.hca.input import graph
from ..common import equivalent_module, equivalent_source
from ..registry import Priority, fuse


@fuse(pattern=("hca_promote", "hca_dot"), kind="hca_kvgate", priority=Priority.SPECIAL)
def gate(groups, ctx):
    return equivalent_module(ctx, groups, graph("hca_kvgate"), (torch.bfloat16, torch.bfloat16), 1)


@fuse(pattern=("mla_inv_rms", "hca_qrotate"), kind="hca_qprep", priority=Priority.SPECIAL)
def query(groups, ctx):
    return equivalent_module(ctx, groups, graph("hca_qprep"), (torch.bfloat16, torch.float32), 1)


def _rows(groups, ctx):
    from aic.importer.hca.cache import import_rows

    if groups != ctx.groups or not ctx.block.arguments:
        return False
    root = groups[0]
    kind = ctx.kind[root].removesuffix("_input")
    ty = ctx.block.arguments[0].type
    if not isinstance(ty, ir.MemRefType) or not ty.has_static_shape or ty.rank < 2:
        return False
    try:
        eps = []
        if kind not in ("hca_compress", "hca_write"):
            eps = [float(ctx.attr(root, name)) for name in ("q_eps", "kv_eps")]
        text = import_rows(kind, ty.shape[0], ty.get_strides_and_offset()[0][0], *eps)
        return equivalent_source(ctx, groups, text)
    except (TypeError, ValueError, OverflowError, ir.MLIRError):
        return False


for _kind in ("hca_compress", "hca_write", "hca_qkv", "hca_qnorm", "hca_store"):
    fuse(pattern=(_kind + "_input", _kind + "_result"), kind=_kind, priority=Priority.SPECIAL)(_rows)
