"""Map fused elementwise statements, including broadcasts, to an ISL GPU grid.

Any remaining sequential dimensions stay inside the per-thread AST.
"""

import islpy as isl

from aic.core.codegen.gpu import GPUBuilder
from aic.core.codegen.isl_ast import IslEmitter
from aic.core.codegen.nvgpu.generic.elementwise_lowering import (
    ElementwisePlan,
    legal_width,
    lower_elementwise,
)
from aic.problems.elementwise import ElementwiseProblem
from aic.core.statement_lowering import statement_arrays
from aic.core.linalg import Program, Stmt
from aic.core.codegen.nvgpu.spec import KernelSpec, kernel_symbol
from aic.sched.nvgpu.common.elementwise import elementwise_schedule


def _thread_ast(st, plan, blocks, threads):
    """Bind ISL parameters to GPU indices and schedule only the remaining loops."""
    axes = plan.schedule.axes
    names = [f"d{i}" for i in range(st.ndim)]
    variables = isl.make_zero_and_vars(names, [*blocks, *threads])
    zero = variables[0]
    dims = [variables[name] for name in names]

    def extent(value, bound):
        return value.ge_set(zero).intersect(value.lt_set(zero + bound))

    domain = zero.domain()
    for i, dim in enumerate(dims):
        if i not in axes or i in plan.guarded_dims:
            domain = domain.intersect(extent(dim, plan.problem.bounds[i]))

    context = zero.domain()
    for axis, dim in enumerate(axes):
        block = variables[blocks[axis]]
        context = context.intersect(extent(block, plan.grid[axis]))
        position = block
        if axis < len(threads):
            thread = variables[threads[axis]]
            tile = plan.schedule.tiles[axis]
            context = context.intersect(extent(thread, tile))
            position = block * tile + thread
        if axis == 0:
            position = position * plan.schedule.width
        domain = domain.intersect(dims[dim].eq_set(position))

    sequential = [dim for i, dim in enumerate(dims) if i not in axes] or [zero]
    schedule = sequential[0].as_map()
    for dim in sequential[1:]:
        schedule = schedule.flat_range_product(dim.as_map())
    schedule = schedule.intersect_domain(domain).set_tuple_name(isl.dim_type.in_, st.name)
    return isl.AstBuild.from_context(context.params()).node_from_schedule_map(
        isl.UnionMap.from_map(schedule)
    )


def _emit_kernel(prog, arrays, name, st, plan):
    b = GPUBuilder(a.mr() for a in arrays)
    b.lines.extend(prog.consts)
    block_ops = (b.block_x_index, b.block_y_index, b.block_z_index)
    thread_ops = (b.thread_x_index, b.thread_y_index)
    rank = len(plan.schedule.axes)
    blocks = {f"block{i}": op() for i, op in enumerate(block_ops[:rank])}
    threads = {f"thread{i}": op() for i, op in enumerate(thread_ops[:rank])}
    ast = _thread_ast(st, plan, tuple(blocks), tuple(threads))
    IslEmitter({st.name: (st, plan.access)}, b.bind_arrays(arrays)).emit(b, ast, {**blocks, **threads})
    return b.func(name)


def extract_elementwise(st: Stmt) -> ElementwiseProblem:
    transposed = any(
        op.array is not None
        and op.dims == [0, 1]
        and op.array.strides is not None
        and tuple(op.array.strides) == (1, op.array.shape[0])
        for op in st.ins
    )
    return ElementwiseProblem(
        tuple(st.bounds),
        tuple(i for i, kind in enumerate(st.iters) if kind == "parallel"),
        tuple(o.array.dtype for o in st.ins if o.array is not None),
        st.out.array.dtype if st.out.array is not None else None,
        transposed,
    )


def gen_elementwise(prog: Program, st: Stmt, idx: int | str, block: tuple[int, int]) -> KernelSpec:
    problem = extract_elementwise(st)
    schedule = elementwise_schedule(problem, block, legal_width(st, problem))
    plan = lower_elementwise(problem, schedule, st, statements=prog.stmts)
    return emit_elementwise(prog, st, idx, plan)


def emit_elementwise(prog: Program, st: Stmt, idx: int | str, plan: ElementwisePlan) -> KernelSpec:
    """Emit the fused statement using the validated axis mapping and vector width."""
    schedule = plan.schedule
    arrays = statement_arrays(st)
    name = kernel_symbol(idx)
    text = _emit_kernel(prog, arrays, name, st, plan)
    spec = KernelSpec(name, text, arrays, plan.grid, schedule.tiles, st)
    spec.elementwise_plan = plan
    return spec
