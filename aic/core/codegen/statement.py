"""Emit an extracted scalar statement with new SSA operands on any backend."""

from aic.core.codegen.dtypes import float32
from aic.core.dialects import arith, llvm_intrinsics, math
from aic.core.ir import asm


_TANH_AFN_F32 = arith.unary_float_signature(float32, arith.FastMathFlags.AFN)


class StatementEmitter:
    """Keep the imported operation attributes and types while rebinding each result."""

    def __init__(self, builder, stmt, *, contract=False):
        self.builder = builder
        self.stmt = stmt
        self.contract = contract

    def emit(self, inputs, accumulator=None):
        stmt = self.stmt
        values = dict(zip(stmt.in_args, inputs, strict=True))
        if accumulator is not None:
            values[stmt.out_arg] = accumulator
        for result, op, operands, signature in stmt.body:
            args = [values.get(x, x) for x in operands]
            if op == math.OpName.TANH and signature == _TANH_AFN_F32:
                values[result] = llvm_intrinsics.tanh(self.builder, args[0], float32, fastmath=arith.FastMathFlags.AFN)
                continue
            if self.contract:
                signature = arith.enable_contract(signature)
            values[result] = self.builder.create(asm.generic_op(op, args, signature))
        return values[stmt.yield_name]

    def emit_lanes(self, inputs, width, accumulators=None):
        """Inputs are indexed by operand and then by lane."""
        return [
            self.emit((inputs[k][lane] for k in range(len(self.stmt.ins))),
                      accumulators[lane] if accumulators is not None else None)
            for lane in range(width)
        ]
