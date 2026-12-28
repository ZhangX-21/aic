"""Register-resident row softmax using separate max and sum collectives."""

import math

from aic.core.codegen.dtypes import f32_hex, float32, index, vector as vector_type
from aic.core.codegen.nvgpu.common.reduction import block_reduce
from aic.core.dialects import arith, math as fmath, memref, vector
from aic.core.dialects.arith import ICmp
from aic.problems.reduction import ReductionOp

from .access import coordinates, store_lanes
from .lowering import RowPlan


def emit_softmax(b, plan: RowPlan, scratch):
    V, T, NW = plan.schedule.width, plan.block[0], plan.warps
    nch, iters = plan.chunks, plan.iterations
    X, O = zip(b.args, b.arg_types)
    vt = vector_type(V, float32)

    block_x = b.block_x_index()
    thread_x = b.thread_x_index()
    ninf = b.f32(-math.inf)
    ix = coordinates(b, plan.problem.shape[:-1], block_x)                     # row -> indices of the leading dims

    def vec_index(ch):
        return [*ix, arith.muli(b, ch, V, index) if V > 1 else ch]

    def lanes(v):
        return [vector.extract(b, v, [l], vt, float32) for l in range(V)] if V > 1 else [v]

    xs = []
    oks = []
    for j in range(iters):
        ch = arith.addi(b, thread_x, j * T, index)
        ok = arith.cmpi(b, ICmp.ULT, ch, nch, index)
        ixs = vec_index(ch)
        if V > 1:
            v = b.if_(ok, lambda: vector.load(b, X, ixs, vt, alignment=4 * V), lambda: b.dense(f32_hex(-math.inf), vt), [vt])
        else:
            v = b.if_(ok, lambda: memref.load(b, X, ixs), lambda: ninf, [float32])
        xs.append(v)
        oks.append((ch, ok))
    xs = [lanes(v) for v in xs]
    mx = ninf
    for e in (e for ls in xs for e in ls):
        mx = arith.maximumf(b, mx, e, float32)
    m = block_reduce(b, mx, ReductionOp.MAXIMUM, thread_x, NW, scratch[0] if scratch else None, compact=plan.compact)
    log2e = b.f32(math.log2(math.e))
    zero = b.f32(0.0)
    es = []
    sm = zero
    for ls in xs:
        es.append([])
        for e in ls:
            e_minus_m = arith.subf(b, e, m, float32)
            ee = fmath.exp2(b, arith.mulf(b, e_minus_m, log2e, float32), float32)
            sm = arith.addf(b, sm, ee, float32)
            es[-1].append(ee)
    s = block_reduce(b, sm, ReductionOp.SUM, thread_x, NW, scratch[1] if scratch else None, compact=plan.compact)
    reciprocal = arith.divf(b, b.f32(1.0), s, float32)
    for (ch, ok), row in zip(oks, es):
        outs = [arith.mulf(b, e, reciprocal, float32) for e in row]
        ixs = vec_index(ch)
        b.if_(ok, lambda: store_lanes(b, O, ixs, outs, float32, 4))
