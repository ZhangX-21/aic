"""Validate elementwise schedules and derive CUDA launch geometry."""

from collections import Counter
from dataclasses import dataclass

from aic.core.codegen.nvgpu.common.constraints import checked_grid
from aic.core.codegen.layout import AccessKind, OperandAccess, StatementAccess, strides
from aic.problems.elementwise import ElementwiseProblem
from aic.core.linalg import Operand, Stmt
from aic.core.statement_lowering import statement_arrays
from aic.core.errors import PolyUnsupported
from aic.sched.poly import check_parallel
from aic.sched.nvgpu.common.elementwise import ElementwiseSchedule

from .broadcast import max_vector_width


@dataclass(frozen=True)
class ElementwisePlan:
    problem: ElementwiseProblem
    schedule: ElementwiseSchedule
    grid: tuple[int, int, int]
    guarded_dims: tuple[int, ...]
    access: StatementAccess
    streaming_params: tuple[int, ...]


def launch_geometry(
    problem: ElementwiseProblem, schedule: ElementwiseSchedule
) -> tuple[tuple[int, int, int], tuple[int, ...]]:
    """Only partial blocks need a guard. Individual vector accesses must be complete."""
    if (not problem.parallel or type(schedule.axes) is not tuple
            or any(type(axis) is not int for axis in schedule.axes)
            or schedule.axes != problem.parallel[-3:][::-1]):
        raise PolyUnsupported("invalid elementwise axis mapping")
    if type(schedule.width) is not int or schedule.width not in (1, 2, 4, 8, 16):
        raise PolyUnsupported("unsupported elementwise vector width")
    if (type(schedule.tiles) is not tuple or len(schedule.tiles) != 3
            or any(type(n) is not int for n in schedule.tiles)):
        raise PolyUnsupported("invalid elementwise block")
    tx, ty, tz = schedule.tiles
    if len(schedule.axes) == 1 and ty != 1:
        raise PolyUnsupported("unmapped y threads would duplicate writes")
    if min(schedule.tiles) < 1 or tx * ty > 1024 or tz != 1:
        raise PolyUnsupported("invalid elementwise block")
    grid = [1, 1, 1]
    guarded = []
    for axis, dim in enumerate(schedule.axes):
        width = schedule.width if axis == 0 else 1
        extent = problem.bounds[dim]
        if extent % width:
            raise PolyUnsupported("partial elementwise vector")
        span = schedule.tiles[axis] * width
        if extent % span:
            guarded.append(dim)
        grid[axis] = -(-extent // span)
    return checked_grid(*grid), tuple(guarded)


def _access(op: Operand, axis: int, width: int) -> OperandAccess:
    if op.array is None:
        return OperandAccess(AccessKind.CONSTANT)
    if width == 1:
        return OperandAccess(AccessKind.SCALAR)
    if axis not in op.dims:
        return OperandAccess(AccessKind.BROADCAST)
    return OperandAccess(AccessKind.VECTOR, min(16, width * op.array.elem_bytes()))


def legal_width(st: Stmt, problem: ElementwiseProblem) -> int:
    """Bound the schedule by the weakest alignment or stride of the mapped operands."""
    if not problem.parallel or st.out.array is None:
        raise PolyUnsupported("elementwise requires a parallel axis and output buffer")
    axis = problem.parallel[-1]
    if axis not in st.out.dims:
        return 1
    return max_vector_width([*st.ins, st.out], axis, problem.bounds[axis])


def _streaming_params(st, schedule, statements):
    """Kernel argument indices with one disjoint, contiguous read per point.

    A vector load may still be a broadcast across rows. Prove the full index
    map, including the physical strides, before selecting a cache hint.
    """
    if (not schedule.streaming or st.out_read or getattr(st, "tag", None)
            or any(kind != "parallel" for kind in st.iters)):
        return ()
    # A separate consumer (e.g. a reduction) may reuse the same buffer.
    uses = Counter(id(op.array) for stmt in statements or (st,) for op in (*stmt.ins, stmt.out))
    params = {id(arr): i for i, arr in enumerate(statement_arrays(st))}
    selected = []
    for op in st.ins:
        arr = op.array
        if (arr is None or arr.alias_of is not None or arr.pinned or uses[id(arr)] != 1
                or tuple(op.dims) != tuple(range(st.ndim))):
            continue
        # Dense and pitched rows are both eligible. A zero or overlapping
        # stride on any varying axis means the same data can be read again.
        span = 1
        for extent, step in zip(reversed(st.bounds), reversed(strides(arr)), strict=True):
            if extent > 1:
                if step < span or (span == 1 and step != 1):
                    break
                span += (extent - 1) * step
        else:
            if span > 1:
                selected.append(params[id(arr)])
    return tuple(selected)


def lower_elementwise(
    problem: ElementwiseProblem, schedule: ElementwiseSchedule, st: Stmt, *, statements=()
) -> ElementwisePlan:
    """Validate a selected schedule and bind the fused statement's physical accesses."""
    parallel = tuple(i for i, kind in enumerate(st.iters) if kind == "parallel")
    if problem.bounds != tuple(st.bounds) or problem.parallel != parallel:
        raise PolyUnsupported("elementwise domain does not match the statement")
    grid, guarded = launch_geometry(problem, schedule)
    check_parallel(st, schedule.axes)
    axis = schedule.axes[0]
    if schedule.width > legal_width(st, problem):
        raise PolyUnsupported("elementwise schedule exceeds operand alignment or stride")
    access = StatementAccess(
        schedule.width,
        tuple(_access(op, axis, schedule.width) for op in st.ins),
        _access(st.out, axis, schedule.width),
    )
    return ElementwisePlan(problem, schedule, grid, guarded, access, _streaming_params(st, schedule, statements))
