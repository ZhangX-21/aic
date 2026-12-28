"""Bind matmul operands and write contiguous groups of fused accumulator values."""

from copy import copy
from math import gcd

from aic.core.codegen.dtypes import float32, vector as vector_type
from aic.core.codegen.nvgpu.generic.broadcast import max_vector_width, vector_width
from aic.core.codegen.statement import StatementEmitter
from aic.core.dialects import arith, math, memref, vector
from aic.core.contraction import epilogue_extras
from aic.core.errors import PolyUnsupported

from ..sm100 import is_sm100
from .elementwise import epilogue_inputs


class MatmulEpilogue:
    def __init__(self, prog, source, stmt):
        self.emitter = StatementEmitter
        self.consts = prog.consts
        self.source = source
        self.stmt = stmt
        self.output = stmt.out.array
        self.extras = epilogue_extras(source, stmt)
        operands = [o for o in stmt.ins if o.array is not source]
        self.max_width = vector_width([*operands, stmt.out], 1, self.output.shape[1])

    def validate_binding(self, shape):
        """Check that mutable operand views still support the planned reads and writes."""
        if self.stmt.out.array is not self.output or tuple(self.output.shape) != shape:
            raise PolyUnsupported("GEMM epilogue output shape or binding changed")
        operands = [o for o in self.stmt.ins if o.array is not None and o.array is not self.source]
        for operand in operands:
            if (not any(operand.array is extra for extra in self.extras)
                    or any(operand.off or ())
                    or any(d not in (0, 1, ("c", 0)) for d in operand.dims)
                    or tuple(operand.array.shape) != tuple(shape[d] if isinstance(d, int) else 1 for d in operand.dims)):
                raise PolyUnsupported("invalid GEMM epilogue operand binding")
        if max_vector_width([*operands, self.stmt.out], 1, shape[1]) < self.max_width:
            raise PolyUnsupported("GEMM epilogue no longer supports its vector width")

    @staticmethod
    def supports_split(stmt):
        """Admit only scalar operations verified for the standalone reduction."""
        op = arith.OpName
        supported = {op.ADDF, op.SUBF, op.MULF, op.MAXIMUMF, op.MINIMUMF, op.NEGF, math.OpName.ABSF}
        return all(name in supported for _, name, _, _ in stmt.body)

    def width(self, contiguous):
        return gcd(self.max_width, contiguous)

    def variants(self, chip, contiguous):
        """Keep the generic implementation first for every legal memory layout."""
        yield self
        if is_sm100(chip) and self.width(contiguous) >= 2:
            from ..sm100.epilogue import PairEmitter, supports_pairs

            if supports_pairs(self.stmt):
                paired = copy(self)
                paired.emitter = PairEmitter
                yield paired

    def bind(self, builder, buffers, contiguous):
        width = self.width(contiguous)
        builder.constants.lines.extend(self.consts)
        return _Writeback(builder, self, buffers, width)


class _Writeback:
    """SSA values cached here are local to one thread's unrolled writeback region."""

    def __init__(self, builder, plan, buffers, width):
        self.b = builder
        self.plan = plan
        self.buffers = buffers
        self.width = width
        self.ty = vector_type(width, float32) if width > 1 else float32
        self.body = plan.emitter(builder, plan.stmt)
        self.broadcasts = {}

    def _load(self, operand, indices, offsets, guards):
        b = self.b
        dims = operand.dims
        name = operand.array.name
        # Use static tile offsets, since equivalent dynamic indices can have distinct SSA names.
        key = (name, dims[0], offsets[dims[0]]) if len(dims) == 1 else None
        if key in self.broadcasts:
            return self.broadcasts[key]
        mem = self.buffers[name]
        pos = [indices[d] if isinstance(d, int) else b.index(0) for d in dims]
        packed = self.width > 1 and 1 in dims
        ty = self.ty if packed else float32

        def read():
            if packed:
                return vector.load(b, mem, pos, ty, alignment=4 * self.width)
            return memref.load(b, mem, pos)

        def zero():
            value = b.f32(0.0)
            return vector.broadcast(b, value, float32, ty) if packed else value

        # A column bias is independent of the row guard, and conversely for a row scale.
        condition = arith.all_of(b, [guards[d] for d in dims if isinstance(d, int)])
        value = read() if condition is None else b.if_(condition, read, zero, [ty])
        lanes = ([vector.extract(b, value, [i], ty, float32) for i in range(self.width)]
                 if packed else [value] * self.width)
        if key is not None:
            self.broadcasts[key] = lanes
        return lanes

    def transform(self, accumulators, indices, offsets, guards):
        """Evaluate the fused statement before a direct or TMA store."""

        def load(operand):
            return self._load(operand, indices, offsets, guards)

        inputs = epilogue_inputs(self.plan.stmt, self.plan.source, accumulators, load)
        return self.body.emit_lanes(inputs, self.width)

    def emit(self, accumulators, indices, offsets, guards):
        """Apply the fused statement and issue one guarded store."""
        b = self.b
        values = self.transform(accumulators, indices, offsets, guards)
        output = self.buffers[self.plan.output.name]

        def store():
            if self.width == 1:
                memref.store(b, values[0], output, indices)
            else:
                packed = vector.from_elements(b, values, self.ty)
                vector.store(b, packed, output, indices, self.ty, alignment=4 * self.width)

        condition = arith.all_of(b, guards)
        if condition is None:
            store()
        else:
            b.if_(condition, store)
