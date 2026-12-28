"""Lower a selected GEMM schedule and emit the product and optional stages."""

from aic.core.errors import PolyUnsupported
from aic.core.linalg import Array
from aic.sched.nvgpu.common.schedule import MmaSyncSchedule, SimtSchedule, SingleCtaSchedule, padded_problem

from .common.padding import Padding, PaddingPlan, padding_symbols
from .common.split_k import reduce_partitions, reduce_peeled, validate_split_epilogue
from .kernel import MatmulProgram
from .lowering import checked_tile, lower_schedule, plan_split_reduction, validate_workspace_parts


def emit_program(problem, schedule, name="aic_mm", reduction_name="aic_reduce_k", *, accumulate=False, epilogue=None, target=None):
    """Emit a standalone program whose caller supplies no initial output."""
    validate_workspace_parts(schedule.parts)
    if accumulate:
        raise PolyUnsupported("standalone GEMM requires zero-initialized accumulators")
    if epilogue is not None and (
        not isinstance(schedule, (SimtSchedule, MmaSyncSchedule)) or schedule.parts <= 1
        or getattr(schedule, "pad_inputs", False)
    ):
        raise PolyUnsupported("fused reduction needs an unpadded split SIMT or mma.sync product")
    output_shape = problem.m, problem.n
    if epilogue is not None:
        validate_split_epilogue(epilogue, output_shape)
    peel = isinstance(schedule, SimtSchedule) and schedule.peel_tail
    if peel and not schedule.pad_inputs:
        raise PolyUnsupported("peeled split-K requires packed standalone inputs")
    logical = problem
    shapes = logical.buffer_shapes[:2] + tuple(tuple(a.shape) for a in (epilogue.extras if epilogue else ()))
    padded = isinstance(schedule, (SingleCtaSchedule, SimtSchedule)) and schedule.pad_inputs
    if padded:
        if isinstance(schedule, SingleCtaSchedule) and schedule.parts != 1:
            raise PolyUnsupported("padded GEMM requires an independent product")
        if isinstance(schedule, SimtSchedule):
            checked_tile(schedule.tile)
        problem = padded_problem(logical, schedule)
    backend, plan = lower_schedule(problem, schedule, target=target)
    if schedule.parts > 1 and not peel:
        wide = isinstance(schedule, SimtSchedule) and schedule.vector_reduce
        reduction_plan = plan_split_reduction((problem.m, problem.n), schedule.parts, output_shape,
                                              epilogue=epilogue, vector_reduce=wide)
    padding_plan = PaddingPlan.lower(logical, problem, reduce=schedule.parts > 1, peel_tail=peel) if padded else None
    # Only emitted stages share the module symbol table. Check before building any of them.
    if schedule.parts > 1:
        symbols = {name}
        if padding_plan:
            symbols.update(symbol for symbol in padding_symbols(name, padding_plan) if symbol is not None)
        if reduction_name in symbols:
            raise PolyUnsupported(f"duplicate GEMM kernel symbol: {reduction_name}")
    if peel:
        reduction = reduce_peeled(reduction_name, logical, problem, schedule.parts, padding_plan.shapes[1])
    padding = Padding.emit(name, padding_plan) if padding_plan else None
    if schedule.parts == 1:
        arrays = ()
        if isinstance(schedule, MmaSyncSchedule):
            arrays = [Array(key, list(shape)) for key, shape in zip("ABC", problem.buffer_shapes)]
        product = backend.emit(plan, name, accumulate=False, epilogue=None, arrays=arrays)
        program = MatmulProgram(product, padding=padding, name=name, input_shapes=shapes)
    else:
        m, n, k = problem.m, problem.n, problem.k
        parts = schedule.parts
        a_shape = padding.shapes[0] if peel else (m, k)
        arrays = [Array(key, list(shape)) for key, shape in zip("ABC", (a_shape, (k, n), (parts * m, n)))]
        product = backend.emit(plan, name, accumulate=False, epilogue=None, arrays=arrays, partial_count=parts)
        if not peel:
            reduction = reduce_partitions(reduction_name, reduction_plan, epilogue=epilogue)
        program = MatmulProgram(product, reduction, (parts, m, n), padding, name, reduction_name, shapes)
    object.__setattr__(program, "_emission", program._binding_fields())
    return program
