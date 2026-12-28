"""Apply a fused normalization to a vector of per-thread inputs."""

from aic.core.codegen.statement import StatementEmitter


def normalize_lanes(b, stmt, inputs, width, *, contract):
    return StatementEmitter(b, stmt, contract=contract).emit_lanes(inputs, width)
