"""Translate Poly memory maps, scalar expressions and fusion into reduction callbacks."""

import os

from aic.core.codegen.nvgpu.common.reduction import combine
from aic.core.codegen.nvgpu.epilogue.elementwise import emit_epilogue
from aic.core.codegen.nvgpu.epilogue.reduction import normalize_lanes
from aic.core.codegen.statement import StatementEmitter
from aic.core.dialects import memref
from aic.problems.reduction import ReductionOp, ReductionProblem
from aic.core.statement_lowering import statement_arrays
from aic.sched.nvgpu.target import NvidiaTarget

from ..generic.broadcast import vector_width
from .access import address, atomic_sum, indices, load_lanes, store_lanes
from .compiler import emit_kernel, plan_reduction
from .lowering import ColumnPlan


def access_key(operand):
    return (id(operand.array), tuple(operand.dims or ()), tuple(operand.off or ()), operand.scalar_ssa)


class PolyBody:
    """Bind one statement and its optional consumers to a kernel's SSA namespace."""

    def __init__(self, b, plan, arrays, constants, st, init, epilogue, norm, *, contract):
        self.b = b
        self.plan = plan
        self.width = plan.schedule.width
        self.mem = b.bind_arrays(arrays)
        b.constants.lines.extend(constants)
        self.st, self.init, self.epilogue, self.norm = st, init, epilogue, norm
        self.output = epilogue.out.array if epilogue is not None else st.out.array
        self.emitter = StatementEmitter(b, st, contract=contract and not plan.problem.column_reduction)

    def load(self, point):
        return [load_lanes(self.b, self.mem, op, point, self.width) for op in self.st.ins]

    def fold(self, accumulator, inputs):
        if self.plan.problem.column_reduction:
            return self.emitter.emit_lanes(inputs, self.width, accumulator)
        for lane in range(self.width):
            accumulator = self.emitter.emit((v[lane] for v in inputs), accumulator)
        return accumulator

    def finish(self, total, seed=None):
        value = combine(self.b, self.plan.problem.operation, self.init if seed is None else seed, total)
        return emit_epilogue(self.b, self.epilogue, self.st.out.array, value)

    def write(self, point, total):
        b, mem, output = self.b, self.mem, self.output
        ix = indices(b, self.st.out, point)
        if self.plan.grid[1] > 1:
            if self.plan.problem.operation is ReductionOp.SUM:
                atomic_sum(b, mem, output, ix, total, flush=self.plan.problem.column_reduction)
            else:
                b.reduce_max_f32(address(b, mem, output, ix), total)
            return
        seed = self.init if self.init is not None else memref.load(b, mem[self.st.out.array.name], ix)
        memref.store(b, self.finish(total, seed), mem[output.name], ix)

    def norm_inputs(self, point, loaded=None):
        cache = {} if loaded is None else {access_key(op): v for op, v in zip(self.st.ins, loaded)}
        inputs = {}
        for k, operand in enumerate(self.norm.ins):
            if operand.array is self.output:
                continue
            key = access_key(operand)
            inputs[k] = cache[key] if key in cache else load_lanes(self.b, self.mem, operand, point, self.width)
        return inputs

    def normalize(self, point, value, inputs):
        src = {k: [value] * self.width if op.array is self.output else inputs[k]
               for k, op in enumerate(self.norm.ins)}
        result = normalize_lanes(self.b, self.norm, src, self.width, contract=self.emitter.contract)
        array = self.norm.out.array
        store_lanes(self.b, self.mem[array.name], indices(self.b, self.norm.out, point),
                    result, array.dtype, array.elem_bytes())


def bindings(st, operation, epilogue, norm):
    """Keep argument order stable while removing fully internal intermediates."""
    if operation is ReductionOp.SOFTMAX:
        return [st.ins[0].array, st.out.array]
    arrays = statement_arrays(st)
    if norm is None:
        if epilogue is None:
            return arrays
        return [a for a in arrays if a is not st.out.array] + [epilogue.out.array]
    internal = [st.out.array]
    if epilogue is not None:
        internal.append(epilogue.out.array)
    result = []
    for array in arrays + statement_arrays(norm):
        if not any(array is other for other in internal + result):
            result.append(array)
    return result


def compile_reduction(prog, st, idx, axis, operation, chip, init=None, epilogue=None, norm=None):
    from aic.core.codegen.nvgpu.spec import KernelSpec, kernel_symbol

    if init is None:
        epilogue = norm = None
    # A split row updates the initialized output directly. Never consume a
    # post-op or a fill whose value must be applied only once.
    allow_split = (init is not None and epilogue is None and norm is None and st.out.array.plain_f32()
                   and not any(st.out.off or ()))
    problem = ReductionProblem(tuple(st.bounds), axis, operation,
                               tuple(o.array.dtype for o in st.ins if o.array is not None),
                               st.out.array.dtype, norm is not None)
    operands = list(st.ins)
    if norm is not None:
        operands.extend([*norm.ins, norm.out])
    elif operation is ReductionOp.SOFTMAX:
        operands.append(st.out)
    contract = os.getenv("AIC_FAST_MATH") == "1"
    width = vector_width(operands, st.ndim - 1, problem.columns)
    plan = plan_reduction(problem, NvidiaTarget(chip), width, allow_split=allow_split)
    arrays = bindings(st, operation, epilogue, norm)

    def bind_body(builder, selected):
        return PolyBody(builder, selected, arrays, prog.consts, st, init, epilogue, norm, contract=contract)

    kernel = emit_kernel(plan, kernel_symbol(idx), [a.mr() for a in arrays], bind_body)
    spec = KernelSpec(kernel.name, kernel.text, arrays, plan.grid, plan.block, st)
    spec.reduction_plan = kernel.plan
    if isinstance(plan, ColumnPlan):
        spec.folds_init = init is not None and plan.grid[1] == 1
    elif operation is not ReductionOp.SOFTMAX:
        spec.folds_init = plan.schedule.splits == 1
        spec.epilogue = epilogue is not None or norm is not None
        spec.norm = norm is not None
    return spec
