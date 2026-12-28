"""Innermost-axis reduction with optional fused normalization."""

from aic.core.codegen.dtypes import float32, index
from aic.core.codegen.nvgpu.common.reduction import block_reduce, identity
from aic.core.dialects import arith
from aic.core.dialects.arith import ICmp

from .access import coordinates
from .kernel import NormalizationBody, ReductionBody
from .lowering import RowPlan


def emit_row(b, plan: RowPlan, scratch, body: ReductionBody | NormalizationBody):
    op = plan.problem.operation
    width = plan.schedule.width
    threads = plan.block[0]
    thread = b.thread_x_index()
    row = coordinates(b, plan.problem.shape[:-1], b.block_x_index())
    split = plan.schedule.splits > 1
    base = arith.muli(b, b.block_y_index(), plan.chunks, index) if split else None

    def point(chunk):
        if split:
            chunk = arith.addi(b, base, chunk, index)
        return [*row, arith.muli(b, chunk, width, index) if width > 1 else chunk]

    partial = identity(b, op)
    retained = []
    if plan.unrolled:
        # All chunks are valid. Keep each chunk's inputs live through the collective.
        batches = []
        for u in range(plan.iterations):
            at = point(arith.addi(b, thread, u * threads, index))
            inputs = body.load(at)
            batches.append(inputs)
            retained.append((at, body.norm_inputs(at, inputs)))
        for inputs in batches:
            partial = body.fold(partial, inputs)
    elif plan.static_fold:
        # Issue independent full-vector loads before folding. Predicate only the tail.
        full, tail = divmod(plan.chunks, threads)

        def load_batch(chunk):
            at = point(chunk)
            return body.load(at)

        batches = [load_batch(arith.addi(b, thread, u * threads, index)) for u in range(full)]
        for inputs in batches:
            partial = body.fold(partial, inputs)
        if tail:
            def remaining():
                return body.fold(partial, load_batch(arith.addi(b, thread, full * threads, index)))
            partial = b.if_(arith.cmpi(b, ICmp.ULT, thread, tail, index), remaining, lambda: partial, [float32])
    else:
        # The loop upper bound handles partial warps without divergent shuffles.
        def step(chunk, acc):
            at = point(chunk)
            return body.fold(acc, body.load(at))

        partial = b.for_(thread, b.index(plan.chunks), b.index(threads), step, [(partial, float32)])

    total = block_reduce(b, partial, op, thread, plan.warps, scratch[0] if scratch else None,
                         compact=plan.compact)

    if not plan.problem.normalize:
        b.if_(arith.cmpi(b, ICmp.EQ, thread, 0, index), lambda: body.write([*row, None], total))
        return

    value = body.finish(total)
    if plan.unrolled:
        for at, inputs in retained:
            body.normalize(at, value, inputs)
    else:
        def write_chunk(chunk):
            at = point(chunk)
            body.normalize(at, value, body.norm_inputs(at))
        b.for_(thread, b.index(plan.chunks), b.index(threads), write_chunk)
