"""P0 specialization for the pure K and Q preparation graph, before Linalg generalization."""
from mlir import ir

from aic.core.dtypes import bfloat16, float32, int64
from aic.importer import UnsupportedOp, norm, quant, rope, transform
from ..common import captures, equivalent_source, module_layouts
from ..registry import Priority, fuse

K_TARGETS = (norm.layer_norm_fp32, rope.rope_neox, transform.hadamard128, quant.rowwise_fp8_quant)
Q_TARGETS = (rope.rope_neox, transform.hadamard128, quant.weighted_rowwise_fp8_quant)
Q_KINDS = ("rope_neox", "hadamard", "weighted_rowwise_fp8_quant")
KINDS = ("layer_norm", "rope_neox", "hadamard", "rowwise_fp8_quant")


def _operands(ctx, groups, query):
    """Use function arguments for complete calls and SSA captures for local chains."""
    whole = groups == ctx.groups
    values = list(ctx.block.arguments)[:-2] if whole else captures(groups)
    kind = ir.MemRefType if whole else ir.RankedTensorType
    if any(not isinstance(v.type, kind) or not v.type.has_static_shape for v in values):
        return None
    source = groups[0].results[0].type
    if not isinstance(source, ir.RankedTensorType) or source.rank != (3 if query else 2):
        return None
    shape = tuple(source.shape)
    inputs = [(tuple(v.type.shape), str(v.type.element_type)) for v in values]
    table = next((s for s, dtype in inputs if len(s) == 2 and dtype == float32), None)
    rotation = [(table, float32), (shape[:1], int64)]
    if query:
        expected = [(shape, bfloat16), *rotation, (shape[:-1], bfloat16)]
    else:
        expected = [(shape, bfloat16), (shape[-1:], float32), (shape[-1:], float32), *rotation]
    # Capture order can differ from FX argument order. The reference checks SSA uses.
    if table is None or (inputs != expected if whole else sorted(inputs) != sorted(expected)):
        return None
    return expected


def _matches(groups, ctx, *, query):
    if (ctx.attr(groups[-2], "rounding") != ("fp32" if query else "bf16")
            or ctx.attr(groups[-3], "rotary_dim") != "64"):
        return False
    operands = _operands(ctx, groups, query)
    if operands is None:
        return False
    if ctx.trace is not None:
        nodes = tuple(ctx.fx[g] for g in groups)
        return ctx.trace.matches_chain(nodes, Q_TARGETS if query else K_TARGETS, 2)

    from aic.importer.replay import indexer_source

    layouts = (module_layouts(ctx, len(operands), 2) if groups == ctx.groups
               else tuple((shape, None) for shape, _ in operands))
    if layouts is None:
        return False
    scalar = ctx.attr(groups[-1], "factor") if query else ctx.attr(groups[0], "epsilon")
    try:
        return equivalent_source(ctx, groups, indexer_source(layouts, float(scalar), query))
    except (UnsupportedOp, TypeError, ValueError, OverflowError, ir.MLIRError):
        return False


@fuse(pattern=KINDS, kind="indexer_k_prepare", priority=Priority.SPECIAL)
def match_indexer_k(groups, ctx):
    return _matches(groups, ctx, query=False)


@fuse(pattern=Q_KINDS, kind="indexer_q_prepare", priority=Priority.SPECIAL)
def match_indexer_q(groups, ctx):
    return _matches(groups, ctx, query=True)
