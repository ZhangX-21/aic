"""Lower and emit the four-stream mHC Pre kernel for SM100."""
from dataclasses import dataclass

from aic.core.codegen.dtypes import (
    WORKGROUP, bfloat16, float32, index, int1, memref_type, vector as vector_type,
)
from aic.core.codegen.layout import strides
from aic.core.codegen.nvgpu.common.constraints import require_flags, require_integers
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.nvgpu.common.reduction import warp_reduce
from aic.core.dialects import arith, gpu, math, memref, nvvm, vector
from aic.core.dialects.arith import ICmp
from aic.problems.mhc.pre import MhcPreProblem
from aic.problems.reduction import ReductionOp
from aic.sched.nvgpu.sm100.mhc.pre import MhcPreSchedule, mhc_pre_schedule
from aic.core.errors import PolyUnsupported

from .common import load_bf16_words, widen


def _div_full(b, x, y):
    """Use full division for the dependent Sinkhorn updates."""
    return nvvm.divf(b, x, y, float32, full=True)


def _xor(b, v, off):
    return gpu.shuffle(b, gpu.ShuffleMode.XOR, v, b.i32(off), b.i32(32), float32)[0]


@dataclass(frozen=True)
class MhcPrePlan:
    problem: MhcPreProblem
    schedule: MhcPreSchedule
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    warps: int
    chunks: int


def lower_mhc_pre(problem, schedule, arrays):
    gm, gs, sc, bs, res, nw, post, comb, li = arrays
    rs_ = strides(res)
    ls_ = strides(li)
    if (rs_[-1] != 1 or rs_[0] % 8 or rs_[1] % 8 or ls_[-1] != 1 or ls_[0] % 8 or strides(nw)[-1] != 1 or res.align < 16 or nw.align < 16
            or li.align < 16):
        raise PolyUnsupported("mhc_pre needs unit-stride rows with 16-byte aligned row starts")
    threads = schedule.threads
    require_integers(problem.tokens, problem.hidden, problem.splits, threads, schedule.early_rows)
    require_flags(schedule.unroll_splits, schedule.pdl)
    if (not 0 < problem.tokens <= 2147483647 or problem.hidden <= 0 or problem.splits < 1
            or threads not in (32, 64, 128, 256) or problem.hidden % (8 * threads)
            or (schedule.unroll_splits and problem.splits > 4) or not 0 <= schedule.early_rows <= 4):
        raise PolyUnsupported("invalid mhc_pre tile")
    return MhcPrePlan(problem, schedule, (problem.tokens, 1, 1), (threads, 1, 1),
                      threads // 32, problem.hidden // (8 * threads))


def gen_mhc_pre(prog, m, idx=0, *, chip=None):
    arrays = m["arrays"]
    problem = MhcPreProblem(arrays[4].shape[0], arrays[4].shape[2], arrays[0].shape[0], **m["cfg"])
    plan = lower_mhc_pre(problem, mhc_pre_schedule(problem, chip), arrays)
    return emit_mhc_pre(prog, arrays, idx, plan)


def emit_mhc_pre(prog, arrays, idx, plan):
    from aic.importer.mhc.compute import sigmoid, weighted_sum
    from aic.core.codegen.nvgpu.spec import KernelSpec, kernel_symbol

    gm, gs, sc, bs, res, nw, post, comb, li = arrays
    problem = plan.problem
    S, hc, h = problem.splits, 4, problem.hidden
    T, V, NW = plan.block[0], plan.chunks, plan.warps
    b = KernelBuilder([a.mr() for a in (gm, gs, sc, bs, res, nw, post, comb, li)],
                      workgroup=[memref_type(4, float32, WORKGROUP), memref_type(NW, float32, WORKGROUP)])
    m_gm, m_gs, m_sc, m_bs, m_res, m_nw, m_post, m_comb, m_li = zip(b.args, b.arg_types)
    m_pre, m_red = zip(b.workgroup, b.workgroup_types)
    c = b.index
    cf = b.f32
    block_x = b.block_x_index()
    thread_x = b.thread_x_index()
    lane = arith.remui(b, thread_x, 32, index)
    warp = arith.divui(b, thread_x, 32, index)

    def sum4(v, axis):
        """sum of the four values of a row (axis 0: lanes 16 + 4 j + k over k) or a column (axis 1: over j) with xor shuffles"""
        if axis == 0:
            o1 = 1
            o2 = 2
        else:
            o1 = 4
            o2 = 8
        v__xor = _xor(b, v, o1)
        a_ = arith.addf(b, v, v__xor, float32)
        a__xor = _xor(b, a_, o2)
        return arith.addf(b, a_, a__xor, float32)

    def total(memref_, indices):
        """the sum over the S splits of the GEMM output"""

        def emit_addf(j, acc):
            memref_value = memref.load(b, memref_, indices(j))
            return arith.addf(b, acc, memref_value, float32)

        if plan.schedule.unroll_splits:
            result = cf(0.0)
            for split in range(S):
                result = emit_addf(c(split), result)
            return result
        return b.for_(c(0), c(S), c(1), emit_addf, [(cf(0.0), float32)])

    def compute_col(v):
        v_offset = arith.muli(b, v, T, index)
        cols_base = arith.addi(b, v_offset, thread_x, index)
        return arith.muli(b, cols_base, 8, index)

    cols = [compute_col(v) for v in range(V)]
    E = plan.schedule.early_rows
    rows = [[None] * hc for _ in range(V)]

    def load_rows(lo, hi):
        for v in range(V):
            for i in range(lo, hi):
                rows[v][i] = load_bf16_words(b, m_res, [block_x, c(i), cols[v]])

    def load_weights():
        return [load_bf16_words(b, m_nw, [col]) for col in cols]

    if plan.schedule.pdl:
        nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)
    if E == hc:
        wts = load_weights()
    load_rows(0, E)

    def warp0():
        """pre, post and the Sinkhorn normalization of comb"""
        lt8 = arith.cmpi(b, ICmp.ULT, lane, 8, index)
        lane_minus_8 = arith.subi(b, lane, 8, index)
        mi = arith.select(b, lt8, lane, lane_minus_8, index)
        q = arith.divf(b, total(m_gs, lambda j: [j, block_x]), cf(float(hc * h)), float32)
        if problem.fleet:
            rmsv_const = cf(1.0)
            q_sqrt = nvvm.sqrt(b, q, nvvm.FPRoundingMode.RN, float32)
            cfg_sum = arith.addf(b, q_sqrt, cf(problem.rms_eps), float32)
            rmsv = arith.divf(b, rmsv_const, cfg_sum, float32)
        else:
            q_plus_cfg = arith.addf(b, q, cf(problem.rms_eps), float32)
            rmsv = math.rsqrt(b, q_plus_cfg, float32)
        mixes = arith.mulf(b, total(m_gm, lambda j: [j, block_x, mi]), rmsv, float32)
        s0 = memref.load(b, m_sc, [c(0)])
        s1 = memref.load(b, m_sc, [c(1)])
        s2 = memref.load(b, m_sc, [c(2)])
        lt4 = arith.cmpi(b, ICmp.ULT, lane, 4, index)
        lt8_selected = arith.select(b, lt8, s1, s2, float32)
        scl = arith.select(b, lt4, s0, lt8_selected, float32)
        bse = memref.load(b, m_bs, [mi])
        mixes_times_scl = arith.mulf(b, mixes, scl, float32)
        t = arith.addf(b, mixes_times_scl, bse, float32)
        sg = sigmoid(b, t, cf(1.0))
        # pre (lanes 0..3) goes to shared memory, post (lanes 4..7) to global memory

        def store_pre():
            sg_plus_cfg = arith.addf(b, sg, cf(problem.pre_eps), float32)
            return memref.store(b, sg_plus_cfg, m_pre, [lane])

        b.if_(lt4, store_pre)
        lane_uge_4 = arith.cmpi(b, ICmp.UGE, lane, 4, index)
        is_post = arith.andi(b, lane_uge_4, lt8, int1)

        def store_post():
            sg_times_cfg = arith.mulf(b, sg, cf(problem.post_mult), float32)
            lane_minus_4 = arith.subi(b, lane, 4, index)
            return memref.store(b, sg_times_cfg, m_post, [block_x, lane_minus_4])

        b.if_(is_post, store_post)
        # Sinkhorn: lane 16 + 4 j + k holds comb[j, k]
        t__xor = _xor(b, t, 1)
        x1 = arith.maxnumf(b, t, t__xor, float32)
        x1__xor = _xor(b, x1, 2)
        x1_max = arith.maxnumf(b, x1, x1__xor, float32)
        dz = arith.subf(b, t, x1_max, float32)
        if problem.fleet:
            dz_product = arith.mulf(b, dz, cf(1.4426950408889634), float32)
            e = math.exp2(b, dz_product, float32)
        else:
            e = math.exp(b, dz, float32)
        e_sum4 = sum4(e, 0)
        e_ratio = arith.divf(b, e, e_sum4, float32)
        cm = arith.addf(b, e_ratio, cf(problem.sink_eps), float32)
        cm_sum4 = sum4(cm, 1)
        cfg_sum = arith.addf(b, cm_sum4, cf(problem.sink_eps), float32)
        cm = arith.divf(b, cm, cfg_sum, float32)
        if problem.repeat > 1:
            def sinkhorn(it, cur):
                cur_sum4 = sum4(cur, 0)
                cfg_sum = arith.addf(b, cur_sum4, cf(problem.sink_eps), float32)
                cur = _div_full(b, cur, cfg_sum)
                cur_sum4 = sum4(cur, 1)
                cfg_sum = arith.addf(b, cur_sum4, cf(problem.sink_eps), float32)
                return _div_full(b, cur, cfg_sum)
            cm = b.for_(c(0), c(problem.repeat - 1), c(1), sinkhorn, [(cm, float32)])

        def store_comb():
            lane_minus_16 = arith.subi(b, lane, 16, index)
            return memref.store(b, cm, m_comb, [block_x, lane_minus_16])

        b.if_(arith.cmpi(b, ICmp.UGE, lane, 16, index), store_comb)

    b.if_(arith.cmpi(b, ICmp.EQ, warp, 0, index), warp0)
    gpu.barrier(b)
    load_rows(E, hc)
    if E != hc:
        wts = load_weights()
    pre = [memref.load(b, m_pre, [c(i)]) for i in range(hc)]
    # ---- weighted sum, bf16 rounding, sum of squares
    sumsq = cf(0.0)
    olr = []
    for v in range(V):
        vals = []
        for jj in range(8):
            values = [widen(b, row[jj // 2], jj % 2) for row in rows[v]]
            acc_bf16 = weighted_sum(b, pre, values, initial=cf(0.0))
            orr = arith.extf(b, acc_bf16, bfloat16, float32)
            sumsq = math.fma(b, orr, orr, sumsq, float32)
            vals.append(orr)
        olr.append(vals)
    sumsq = warp_reduce(b, sumsq, ReductionOp.SUM)
    if NW == 1:
        tot = sumsq
    else:
        b.if_(arith.cmpi(b, ICmp.EQ, lane, 0, index), lambda: memref.store(b, sumsq, m_red, [warp]))
        gpu.barrier(b)
        # Repeat the partials in each lane group. Upper butterfly rounds only added zeros.
        source = arith.remui(b, lane, NW, index)
        tot = memref.load(b, m_red, [source])
        for off in (4, 2, 1):
            if off < NW:
                tot = arith.addf(b, tot, _xor(b, tot, off), float32)
    tot_ratio = arith.divf(b, tot, cf(float(h)), float32)
    cfg_sum = arith.addf(b, tot_ratio, cf(problem.norm_eps), float32)
    rn = math.rsqrt(b, cfg_sum, float32)
    for v in range(V):

        def compute_out(jj):
            olr_times_rn = arith.mulf(b, olr[v][jj], rn, float32)
            olr_product = arith.mulf(b, olr_times_rn, widen(b, wts[v][jj // 2], jj % 2), float32)
            return arith.truncf(b, olr_product, float32, bfloat16)

        outs = [compute_out(jj) for jj in range(8)]
        outs_vec = vector.from_elements(b, outs, vector_type(8, bfloat16))
        vector.store(b, outs_vec, m_li, [block_x, cols[v]], vector_type(8, bfloat16), alignment=16)
    if plan.schedule.pdl:
        nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)
    symbol = kernel_symbol(idx)
    spec = KernelSpec(symbol, b.func(symbol), arrays, plan.grid, plan.block, prog.stmts[0])
    spec.pdl = plan.schedule.pdl
    spec.input_alignment = {a.ssa: 16 if i >= 4 else 4 for i, a in enumerate(arrays[:6])}
    return spec
