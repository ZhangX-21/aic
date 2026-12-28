"""Match the entire function including input order and all output stores."""
import torch

from ..common import equivalent_module
from ..registry import Priority, fuse


def _matches(ctx, groups, kind):
    from aic.importer.mla.decode import graph

    if groups != ctx.groups:
        return False
    eps = None
    if kind in ("mla_qnorm", "mla_knorm"):
        try:
            eps = float(ctx.attr(groups[0], "epsilon"))
        except (TypeError, ValueError):
            return False
    types = [torch.bfloat16, torch.bfloat16]
    if kind in ("mla_postmix_gate_quant", "mla_mix_outputs"):
        types.append(torch.bfloat16)
    if kind == "mla_rope":
        types.extend([torch.float32, torch.int64])
    outputs = {"mla_knorm": 1, "mla_mix_outputs": 3}.get(kind, 2)
    return equivalent_module(ctx, groups, graph(kind, eps), types, outputs)


@fuse(pattern=("mla_inv_rms", "mla_affine", "mla_mx"), kind="mla_qnorm", priority=Priority.SPECIAL)
def qnorm(groups, ctx):
    return _matches(ctx, groups, "mla_qnorm")


@fuse(pattern=("mla_inv_rms", "mla_affine"), kind="mla_knorm", priority=Priority.SPECIAL)
def knorm(groups, ctx):
    return _matches(ctx, groups, "mla_knorm")


@fuse(pattern=("mla_gate", "mla_mx"), kind="mla_gatequant", priority=Priority.SPECIAL)
def gatequant(groups, ctx):
    return _matches(ctx, groups, "mla_gatequant")


@fuse(pattern=("mla_angles", "mla_rotate"), kind="mla_rope", priority=Priority.SPECIAL)
def rope(groups, ctx):
    return _matches(ctx, groups, "mla_rope")


@fuse(pattern=("mla_token_mix", "mla_gate_outputs"), kind="mla_mix_outputs", priority=Priority.SPECIAL)
def mix_outputs(groups, ctx):
    return _matches(ctx, groups, "mla_mix_outputs")


@fuse(pattern=("mla_gather_mix", "mla_gate", "mla_mx"), kind="mla_postmix_gate_quant", priority=Priority.SPECIAL)
def postmix_gate(groups, ctx):
    return _matches(ctx, groups, "mla_postmix_gate_quant")
