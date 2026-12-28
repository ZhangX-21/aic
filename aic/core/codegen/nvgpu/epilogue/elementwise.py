"""Bind scalar and tensor inputs to the values produced by a fused kernel."""

from aic.core.codegen.statement import StatementEmitter
from aic.core.errors import PolyUnsupported


def epilogue_inputs(stmt, source, accumulators, load=None):
    """Return each statement input as a group of SSA lanes."""
    inputs = []
    for operand in stmt.ins:
        if operand.array is None:
            inputs.append([operand.scalar_ssa] * len(accumulators))
        elif operand.array is source:
            inputs.append(accumulators)
        elif load is not None:
            inputs.append(load(operand))
        else:
            raise PolyUnsupported("epilogue requires an additional array operand")
    return inputs


def emit_epilogue(b, stmt, source, value):
    if stmt is None:
        return value
    inputs = epilogue_inputs(stmt, source, [value])
    return StatementEmitter(b, stmt).emit_lanes(inputs, 1)[0]
