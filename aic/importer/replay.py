"""Recreate a closed call using the registered lowering, including all returned values."""
import operator
from functools import lru_cache

import torch

from .driver import import_fx
from . import fp8, quant, rope, select
from .mhc import mix
from .common import UnsupportedOp
from .registry import lookup


# Only these exact positional contracts support whole-call verification.
_CALLS = {
    "fp8_block_gemm": fp8.BLOCK_GEMM,
    "mhc_post": mix.MHC_POST,
    "mhc_head": mix.MHC_HEAD,
    "mhc_pre_big_fuse": mix.MHC_PRE_BIG_FUSE,
    "group_quant_ue8m0": quant.GROUP_QUANT_UE8M0,
    "postmix_quant": quant.POSTMIX_QUANT,
    "postmix_rope_quant": quant.POSTMIX_ROPE_QUANT,
    "q_norm_rope": rope.Q_NORM_ROPE,
    "rope": rope.ROPE,
    "split_topk": select.SPLIT_TOPK,
}


def call_kind(target):
    spec = lookup(target)
    return next((kind for kind, contract in _CALLS.items() if spec is contract), None)


@lru_cache(maxsize=128)
def call_source(kind, specs, operands, results, regions, order=(), output_order=()):
    graph = torch.fx.Graph()
    inputs = [torch.empty_strided(shape, strides, dtype=dtype, device="meta") if strides else
              torch.empty(shape, dtype=dtype, device="meta") for shape, strides, dtype in specs]
    args = [graph.placeholder(f"x{i}") for i in range(len(inputs))]
    if order:
        args = [args[i] for i in order]
    if kind == "_scaled_mm":
        a, b, sa, sb = args
        bt = graph.call_function(torch.ops.aten.t.default, (b,))
        call = graph.call_function(torch.ops.aten._scaled_mm.default, (a, bt, sa, sb, None, None, torch.bfloat16))
    else:
        values = iter(args)
        actual = tuple(next(values) if v is None else v for v in operands)
        target = _CALLS[kind].overload()
        if target is None:
            raise UnsupportedOp(f"no framework binding for {kind}")
        call = graph.call_function(target, actual)
    graph.output(call if results == 1 else tuple(graph.call_function(operator.getitem, (call, i))
                                                for i in (output_order or range(results))))
    gm = torch.fx.GraphModule({}, graph)
    if kind in ("rope", "q_norm_rope", "postmix_rope_quant"):
        # Independent of the imported graph and its producer's local bindings:
        # use the same rounded primitive as packed lowering.
        from aic.core.rope import rotate_components
        from .common import ImporterEmitter
        from .driver import _import_fx

        emitter = ImporterEmitter()
        emitter.rotation = rotate_components
        return _import_fx(gm, inputs, "main", emitter, strided=True, compute_regions=regions)[0]
    return import_fx(gm, inputs, compute_regions=regions, strided=True)[0]


@lru_cache(maxsize=32)
def indexer_source(layouts, scalar, query):
    """Lower the registered definitions on meta tensors. Cache text, never context-owned IR."""
    from .mla.decode import prepare_graph, prepare_q_graph

    types = (torch.bfloat16, torch.float32, torch.float32, torch.float32, torch.int64)
    if query:
        types = (torch.bfloat16, torch.float32, torch.int64, torch.bfloat16)
    graph = prepare_q_graph if query else prepare_graph
    args = [torch.empty_strided(shape, strides, dtype=dt, device="meta") if strides else
            torch.empty(shape, dtype=dt, device="meta")
            for (shape, strides), dt in zip(layouts, types, strict=True)]
    text, _ = import_fx(graph(scalar), args, strided=True, compute_regions=True)
    return text


def attention_source(inputs, query, transposed, scale, width, *, regions=False):
    """Recreate independent ATen calls for verification of external decode IR."""

    graph = torch.fx.Graph()
    args = [graph.placeholder(f"x{i}") for i in range(2)]
    q, kv = args[query], args[1 - query]
    aten = torch.ops.aten
    call = graph.call_function
    lhs, rhs = (kv, q) if transposed else (q, kv)
    scores = call(aten.bmm.default, (lhs, call(aten.transpose.int, (rhs, 1, 2))))
    scaled = call(aten.mul.Tensor, (scores, scale))
    prob = call(aten._softmax.default, (scaled, 1 if transposed else -1, False))
    if transposed:
        prob = call(aten.transpose.int, (prob, 1, 2))
    view = call(aten.slice.Tensor, (kv, 2, 0, width))
    graph.output(call(aten.bmm.default, (prob, view)))
    return import_fx(torch.fx.GraphModule({}, graph), inputs, compute_regions=regions)[0]


def embedding_source(inputs, table, copies, regions):
    graph = torch.fx.Graph()
    args = [graph.placeholder(f"x{i}") for i in range(2)]
    aten = torch.ops.aten
    value = graph.call_function(aten.embedding.default, (args[table], args[1 - table]))
    if copies:
        value = graph.call_function(aten.unsqueeze.default, (value, 1))
        value = graph.call_function(aten.expand.default, (value, [-1, copies, -1]))
        value = graph.call_function(aten.clone.default, (value,))
    graph.output(value)
    return import_fx(torch.fx.GraphModule({}, graph), inputs, compute_regions=regions, strided=True)[0]
