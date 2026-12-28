"""Prove a mutable row reduction against the actual softmax importer."""
import os
from functools import lru_cache

from aic.core.linalg import Operand, Stmt
from aic.core.semantics import reference_program, statement_key
from aic.core.errors import PolyUnsupported
from aic.sched.nvgpu.common.reduction import softmax_fits


def _key(p, statements):
    slots = {}

    def array(a):
        slot = slots.setdefault(id(a), len(slots))
        return slot, a.shape, a.dtype

    return [(getattr(s, "tag", "").split(":")[1:2], statement_key(p, s, array)) for s in statements]


@lru_cache(maxsize=64)
def _expected(shape):
    import torch
    from aic.importer import import_fx

    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    graph.output(graph.call_function(torch.ops.aten._softmax.default, (x, -1, False)))
    text, _ = import_fx(torch.fx.GraphModule({}, graph), [torch.empty(shape, device="meta")])
    p = reference_program(text)
    return _key(p, p.stmts)


def proven_row(program, statements, shape):
    if not shape or not softmax_fits(shape[-1]):
        return False
    try:
        return _key(program, statements) == _expected(tuple(shape))
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, PolyUnsupported):
        return False


def fuse_softmax(prog):
    from aic.fusion.nvgpu import softmax_spans

    if any(getattr(st, "softmax", False) for st in prog.stmts):
        raise PolyUnsupported("unexpected pre-lowered softmax")
    if os.environ.get("AIC_SOFTMAX", "1") != "1":
        return
    for span, x, dv, inner in softmax_spans(prog):
        if not proven_row(prog, span, x.shape):
            continue
        new = Stmt(dv.name, dv.ndim, dv.bounds, dv.iters, [Operand(array=x, dims=list(range(dv.ndim)))], dv.out, False,
                   [], dv.in_args[0], dv.in_args[:1], dv.out_arg)
        new.softmax = True
        removed = {id(t) for t in span if t is not dv}
        prog.stmts[:] = [new if t is dv else t for t in prog.stmts if id(t) not in removed]
        prog.arrays[:] = [a for a in prog.arrays if id(a) not in inner]
    prog.discard_stale_groups()
