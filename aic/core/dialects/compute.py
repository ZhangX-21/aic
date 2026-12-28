"""MLIR context registration and generic assembly for aic/csrc/AIC.td."""

import re

from ..ir import asm
from ..ir.builder import typed_results, unpack_operands


def register_dialect(ctx):
    if ctx.is_registered_operation("aic.compute"):
        return
    try:
        import _aic_compute
    except ImportError as exc:
        raise ImportError("Build the AIC dialect with scripts/build_mlir.sh --compute-only in the MLIR Python environment") from exc
    _aic_compute.register_dialect(ctx._CAPIPtr)


def compute(builder, kind, origin, lines, outputs, semantics=None):
    """Use the existing SSA names inside the block and expose fresh names outside."""
    names, types = unpack_operands("aic.yield", outputs)
    if not names:
        raise ValueError("aic.compute requires at least one output")
    attrs = f"op_kind = {asm.string(kind)}, origin = {asm.string(origin)}"
    for key, value in (semantics or {}).items():
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_$.]+", key):
            raise ValueError(f"invalid aic.compute semantic attribute {key!r}")
        attrs += f", aic.{key} = {asm.string(value)}"
    signature = asm.functional_type([], types)
    term = asm.generic_op("aic.yield", names, ": " + asm.functional_type(types, []))
    result = builder.create(
        '"aic.compute"() (', results=len(types), name_hint="group",
        region=[*lines, "    " + term], trailer=f") {{{attrs}}} : {signature}",
    )
    result = typed_results(result, types)
    return (result,) if len(types) == 1 else result
