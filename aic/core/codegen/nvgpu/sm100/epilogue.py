"""Pair adjacent accumulator lanes for Blackwell FP32 arithmetic."""

from aic.core.codegen.dtypes import float32, float32x2
from aic.core.dialects import arith, vector

_BINARY = {
    arith.OpName.ADDF: arith.addf,
    arith.OpName.SUBF: arith.subf,
    arith.OpName.MULF: arith.mulf,
    arith.OpName.MAXIMUMF: arith.maximumf,
    arith.OpName.MINIMUMF: arith.minimumf,
}
_SIGNATURE = arith.binary_float_signature(float32)


def supports_pairs(stmt):
    """Keep other types, rounding modes and fast-math flags on the generic emitter."""
    return bool(stmt.body) and all(op in _BINARY and sig == _SIGNATURE for _, op, _, sig in stmt.body)


class PairEmitter:
    def __init__(self, builder, stmt):
        self.b = builder
        self.stmt = stmt
        self.constants = {}

    def emit_lanes(self, inputs, width):
        b = self.b
        result = []
        for start in range(0, width, 2):
            values = {name: vector.from_elements(b, lanes[start:start + 2], float32x2)
                      for name, lanes in zip(self.stmt.in_args, inputs, strict=True)}
            for dest, op, args, _ in self.stmt.body:
                for arg in args:
                    if arg not in values:
                        if arg not in self.constants:
                            self.constants[arg] = vector.broadcast(b, arg, float32, float32x2)
                        values[arg] = self.constants[arg]
                values[dest] = _BINARY[op](b, values[args[0]], values[args[1]], float32x2)
            pair = values[self.stmt.yield_name]
            result.extend(vector.extract(b, pair, [i], float32x2, float32) for i in range(2))
        return result
