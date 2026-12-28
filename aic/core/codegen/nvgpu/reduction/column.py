"""Column reduction with interleaved warp groups and one partial per warp."""

from aic.core.codegen.dtypes import float32, index, int1
from aic.core.codegen.nvgpu.common.reduction import combine, identity, warp_reduce
from aic.core.dialects import arith, gpu, memref
from aic.core.dialects.arith import ICmp

from .access import coordinates
from .kernel import ReductionBody
from .lowering import ColumnPlan


def emit_column(b, plan: ColumnPlan, red, body: ReductionBody):
    comb = plan.problem.operation
    R, V, cv = plan.problem.shape[-2], plan.schedule.width, plan.chunks
    CVL, G = plan.column_lanes, plan.row_groups
    RL = plan.block[0] // CVL
    rps = plan.rows_per_split
    c = b.index

    block_x = b.block_x_index()
    block_y = b.block_y_index()
    block_z = b.block_z_index()
    thread_x = b.thread_x_index()
    thread_y = b.thread_y_index()
    lead = coordinates(b, plan.problem.shape[:-2], block_z)                # indices of the leading (batch) dims
    cl_ = arith.remui(b, thread_x, CVL, index) if CVL < 32 else thread_x           # column lane
    if RL > 1:
        thread_y_offset = arith.muli(b, thread_y, RL, index)
        thread_x_div_cvl = arith.divui(b, thread_x, CVL, index)
        rg = arith.addi(b, thread_y_offset, thread_x_div_cvl, index)
    else:
        rg = thread_y   # row group of this thread
    block_x_offset = arith.muli(b, block_x, CVL, index)
    colv_raw = arith.addi(b, block_x_offset, cl_, index)
    act = arith.cmpi(b, ICmp.ULT, colv_raw, cv, index)
    colv = arith.select(b, act, colv_raw, c(0), index)         # inactive threads read column 0 and never store
    col = arith.muli(b, colv, V, index) if V > 1 else colv
    r0 = arith.muli(b, block_y, rps, index)
    r1_base = arith.addi(b, r0, rps, index)
    r1 = arith.minui(b, r1_base, R, index)
    start_base = arith.addi(b, r0, rg, index)
    start = arith.minui(b, start_base, r1, index)    # a thread whose first row is past the end gets zero rows
    ident = identity(b, comb)

    def rows_loop(lb, ub, U, init):
        """scf.for over rows lb, lb+G*U, ... < ub; each trip loads U rows first (independent loads in flight), then folds."""
        def trip(i, *accs):
            loaded = []
            for u in range(U):
                row = i if u == 0 else arith.addi(b, i, G * u, index)
                point = [*lead, row, col]
                loaded.append(body.load(point))
            cur = list(accs)
            for lanes_of in loaded:
                cur = body.fold(cur, lanes_of)
            return tuple(cur)
        res = b.for_(lb, ub, c(G * U), trip, [(x, float32) for x in init])
        return list(res) if V > 1 else [res]

    U = plan.unroll
    r1_minus_start = arith.subi(b, r1, start, index)
    nrows_base = arith.addi(b, r1_minus_start, G - 1, index)
    nrows = arith.divui(b, nrows_base, G, index)      # rows of this thread (start <= r1, see clamp)
    nrows_div_u = arith.divui(b, nrows, U, index)
    nrows_offset = arith.muli(b, nrows_div_u, G * U, index)
    main_end = arith.addi(b, start, nrows_offset, index)
    finals = rows_loop(main_end, r1, 1, rows_loop(start, main_end, U, [ident] * V))

    def slot(l):
        if V > 1:
            cl_offset = arith.muli(b, cl_, V, index)
            return arith.addi(b, cl_offset, l, index)
        else:
            return cl_

    # Lanes that own the same column exchange register partials first.
    partials = [warp_reduce(b, value, comb, CVL) for value in finals]

    def publish():
        for lane, partial in enumerate(partials):
            memref.store(b, partial, red, [thread_y, slot(lane)])

    if CVL == 32:
        publish()
    else:
        b.if_(arith.cmpi(b, ICmp.ULT, thread_x, CVL, index), publish)
    gpu.barrier(b)

    def write():
        for l in range(V):
            sl = slot(l)
            tot = None
            for k in range(plan.block[1]):
                q = memref.load(b, red, [c(k), sl])
                tot = q if tot is None else combine(b, comb, tot, q)
            body.write([*lead, None, arith.addi(b, col, l, index)], tot)
    rg_eq_0 = arith.cmpi(b, ICmp.EQ, rg, 0, index)
    b.if_(arith.andi(b, rg_eq_0, act, int1), write)
