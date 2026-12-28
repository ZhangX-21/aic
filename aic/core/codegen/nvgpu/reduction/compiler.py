"""Select a legal CUDA plan and emit a kernel independently of the graph frontend."""

from aic.core.codegen.dtypes import WORKGROUP, float32, memref_type
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.problems.reduction import ReductionOp
from aic.core.errors import PolyUnsupported
from aic.sched.nvgpu.common.reduction import reduction_schedules

from .column import emit_column
from .kernel import ReductionKernel
from .lowering import ColumnPlan, lower_reduction
from .row import emit_row
from .softmax import emit_softmax


def plan_reduction(problem, target, legal_width, *, allow_split=False):
    if not problem.shape or min(problem.shape) <= 0 or legal_width < 1:
        raise PolyUnsupported("empty reduction domain or invalid access width")
    rejected = []
    try:
        for schedule in reduction_schedules(problem, legal_width, target, allow_split=allow_split):
            try:
                return lower_reduction(problem, schedule, legal_width=legal_width)
            except PolyUnsupported as exc:
                rejected.append(f"{schedule}: {exc}")
    except ValueError as exc:
        raise PolyUnsupported(f"invalid reduction schedule option: {exc}") from exc
    raise PolyUnsupported("no legal reduction schedule: " + "; ".join(rejected))


def emit_kernel(plan, name, arg_types, bind_body=None):
    """Dense softmax uses two fixed buffers. Lowering's legal_width proves base alignment."""
    if plan.problem.operation is ReductionOp.SOFTMAX:
        expected = memref_type(plan.problem.shape, float32)
        arg_types = tuple(arg_types)
        if arg_types != (expected, expected):
            raise PolyUnsupported(f"softmax requires two dense buffers of type {expected}")
    if isinstance(plan, ColumnPlan):
        workgroup = [memref_type(plan.scratch_shape, float32, WORKGROUP)]
    else:
        workgroup = [memref_type(plan.warps, float32, WORKGROUP)] * plan.scratch_buffers
    b = KernelBuilder(arg_types, workgroup=workgroup)
    scratch = list(zip(b.workgroup, workgroup))
    if plan.problem.operation is ReductionOp.SOFTMAX:
        emit_softmax(b, plan, scratch)
    else:
        if bind_body is None:
            raise ValueError("row and column reductions require a body")
        body = bind_body(b, plan)
        if isinstance(plan, ColumnPlan):
            emit_column(b, plan, scratch[0], body)
        else:
            emit_row(b, plan, scratch, body)
    return ReductionKernel(name, b.func(name), plan)
