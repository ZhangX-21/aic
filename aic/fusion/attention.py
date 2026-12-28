"""MLA decode topology over complete FX operators before region emission."""
import torch

from .driver import discover, select
from .registry import Priority, fuse, registry


def _op(n, target):
    return isinstance(n, torch.fx.Node) and n.op == "call_function" and n.target is target


def _input(node, target):
    return node.args[0] if _op(node, target) and node.args else None


@fuse(priority=Priority.SPECIAL, root="fx.bmm", kind="mla_decode_fx")
def decode(last, ctx):
    """Match softmax(Q @ KV.T) or softmax(KV @ Q.T).T with a shared KV slice."""
    if last is not ctx.groups[-1] or len(last.args) != 2:
        return None
    aten = torch.ops.aten
    prob, view = last.args
    kv = _input(view, aten.slice.Tensor)
    if kv not in ctx.inputs:
        return None

    transposed = _op(prob, aten.transpose.int)
    sm = _input(prob, aten.transpose.int) if transposed else prob
    scale = _input(sm, aten._softmax.default)
    scores = _input(scale, aten.mul.Tensor)
    if not _op(scores, aten.bmm.default) or len(scores.args) != 2:
        return None
    if len(scale.args) != 2 or type(scale.args[1]) not in (int, float):
        return None

    lhs, rhs = scores.args
    source = _input(rhs, aten.transpose.int)
    q, shared = (source, lhs) if transposed else (lhs, source)
    if shared is not kv or q not in ctx.inputs:
        return None

    ctx.roles = {last: "pv", view: "view", sm: "sm", scale: "scale", scores: "qk",
                 rhs: "tq" if transposed else "tkv"}
    if transposed:
        ctx.roles[prob] = "tp"
    return tuple(n for n in ctx.groups if n in ctx.roles)


class AttentionContext:
    def __init__(self, gm):
        self.inputs = tuple(n for n in gm.graph.nodes if n.op == "placeholder")
        self.groups = tuple(n for n in gm.graph.nodes if n.op == "call_function")
        self.order = {n: i for i, n in enumerate(self.groups)}
        self.kind = {n: "fx.bmm" if _op(n, torch.ops.aten.bmm.default) else "fx.other" for n in self.groups}
        self.family = dict.fromkeys(self.groups, "fx")
        self.claimed = set()
        self.roles = None

    def is_legal(self, chain):
        if len(self.inputs) != 2 or not all(n.users for n in self.inputs) or chain != self.groups:
            return False
        if any(len(n.users) != 1 for n in chain):
            return False
        last = chain[-1]
        output, = last.users
        return (output.op == "output" and output.args[0] in (last, (last,), [last])
                and all(next(iter(n.users)) in self.order for n in chain[:-1]))


def match_attention(gm):
    ctx = AttentionContext(gm)
    candidates = select(ctx, discover(ctx, registry))
    return ctx.roles if candidates else None
