"""Four-stream HC Head. Share FP32 weight loads across tokens, then reduce and mix in one CTA."""

from dataclasses import dataclass

from aic.core.codegen import dtypes as dt
from aic.core.codegen.layout import strides
from aic.core.codegen.nvgpu.common.constraints import require_integers
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.nvgpu.common.reduction import warp_reduce
from aic.core.dialects import arith, gpu, math, memref, vector
from aic.problems.mhc.head import HcHeadProblem
from aic.core.errors import PolyUnsupported
from aic.problems.reduction import ReductionOp
from aic.sched.nvgpu.sm100.mhc.head import HcHeadSchedule, hc_head_schedule

from .common import load_bf16_words, widen


@dataclass(frozen=True)
class HcHeadPlan:
    problem: HcHeadProblem
    schedule: HcHeadSchedule
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    warps: int
    chunks: int


def lower_hc_head(problem, schedule, arrays):
    x, fn, _, _, y = arrays
    tile = schedule.tokens_per_block
    require_integers(tile, problem.tokens, problem.hidden)
    if not 1 <= tile <= 8 or problem.hidden <= 0 or problem.hidden % 2048:
        raise PolyUnsupported("invalid mhc_head tile")
    blocks = -(-problem.tokens // tile)
    if not 1 <= blocks < 2**31:
        raise PolyUnsupported("invalid mhc_head grid")
    xs, fs, ys = strides(x), strides(fn), strides(y)
    if (
        xs[-1] != 1
        or xs[0] % 8
        or xs[1] % 8
        or fs[-1] != 1
        or fs[0] % 4
        or ys[-1] != 1
        or ys[0] % 8
        or x.align < 16
        or fn.align < 16
        or y.align < 16
    ):
        raise PolyUnsupported("mhc_head needs unit-stride rows with 16-byte aligned row starts")
    return HcHeadPlan(problem, schedule, (blocks, 1, 1), (256, 1, 1), 8, problem.hidden // 2048)


def gen_hc_head(prog, match, idx=0):
    arrays = match["arrays"]
    tokens, _, hidden = arrays[0].shape
    problem = HcHeadProblem(tokens, hidden, **match["cfg"])
    plan = lower_hc_head(problem, hc_head_schedule(problem), arrays)
    return emit_hc_head(prog, arrays, idx, plan)


def _extract(b, value, element_type):
    packed_type = dt.vector([4], element_type)
    return [vector.extract(b, value, [k], packed_type, element_type) for k in range(4)]


def emit_hc_head(prog, arrays, idx, plan):
    from aic.core.codegen.nvgpu.spec import KernelSpec, kernel_symbol

    x, fn, sc, bs, y = arrays
    symbol = kernel_symbol(idx)
    types = [array.mr() for array in arrays]
    tokens = plan.schedule.tokens_per_block
    shared = [dt.memref_type([size], dt.float32, dt.WORKGROUP)
              for size in (plan.warps * 5 * tokens, 4 * tokens)]
    b = KernelBuilder(types, workgroup=shared)
    operands = zip(b.args + b.workgroup, types + shared, strict=True)
    _head_body(b, plan, *operands)
    text = b.func(symbol)
    spec = KernelSpec(symbol, text, arrays, plan.grid, plan.block, prog.stmts[0])
    # Row strides are static, but a cached graph can receive a different storage offset.
    spec.input_alignment = {x.ssa: 16, fn.ssa: 16, sc.ssa: 4, bs.ssa: 4}
    return spec


def _head_body(b, plan, streams, weights, scale, bias, output, partials, gates):
    from aic.importer.mhc.compute import head_gate, weighted_sum

    problem = plan.problem
    T, hc, h = problem.tokens, 4, problem.hidden
    TB, NT = plan.schedule.tokens_per_block, plan.block[0]
    NW, HC = plan.warps, plan.chunks
    NC, V = hc * HC, 5 * TB
    c, cf = b.index, b.f32
    bid, tx = b.block_x_index(), b.thread_x_index()
    lane, warp = arith.remui(b, tx, c(32), dt.index), arith.divui(b, tx, c(32), dt.index)
    tok0 = arith.muli(b, bid, c(TB), dt.index)
    toks = [arith.addi(b, tok0, c(t), dt.index) for t in range(TB)]
    tokc = toks if T % TB == 0 else [
        arith.minui(b, tk, c(T - 1), dt.index) for tk in toks
    ]  # the clamped token index serves the loads of a ragged last block
    mix = [[cf(0.0)] * hc for _ in range(TB)]
    sumsq = [cf(0.0)] * TB
    # ---- pass 1
    for ch in range(NC):
        m_, dd = ch // HC, ch % HC
        d = arith.addi(b, arith.muli(b, tx, c(8), dt.index), c(dd * NT * 8), dt.index)
        k = arith.addi(b, d, c(m_ * h), dt.index)
        k4 = arith.addi(b, k, c(4), dt.index)
        fnv = []
        for r in range(hc):
            lo = vector.load(b, weights, [c(r), k], dt.vector([4], dt.float32), alignment=16)
            hi = vector.load(b, weights, [c(r), k4], dt.vector([4], dt.float32), alignment=16)
            fnv.append(
                _extract(b, lo, dt.float32) + _extract(b, hi, dt.float32)
            )
        for t in range(TB):
            xw = load_bf16_words(b, streams, [tokc[t], c(m_), d])
            xf = [widen(b, xw[j // 2], j % 2) for j in range(8)]
            for j in range(8):
                for r in range(hc):
                    mix[t][r] = math.fma(b, fnv[r][j], xf[j], mix[t][r], dt.float32)
                sumsq[t] = math.fma(b, xf[j], xf[j], sumsq[t], dt.float32)
    # ---- block reduction of the 5 values of each token
    vals = [v for t in range(TB) for v in mix[t] + [sumsq[t]]]
    red = [warp_reduce(b, v, ReductionOp.SUM) for v in vals]
    l0 = arith.cmpi(b, arith.ICmp.EQ, lane, c(0), dt.index)
    wbase = arith.muli(b, warp, c(V), dt.index)

    def store_partials():
        for i, v in enumerate(red):
            memref.store(
                b, v, partials, [arith.addi(b, wbase, c(i), dt.index)]
            )

    b.if_(l0, store_partials)
    gpu.barrier(b)
    # ---- pre of the tokens, one thread each
    is_t = arith.cmpi(b, arith.ICmp.ULT, tx, c(TB), dt.index)

    def compute_gates():
        base_i = arith.muli(b, tx, c(5), dt.index)
        sums = []
        for i in range(5):
            acc = cf(0.0)
            for wi in range(NW):
                ld = memref.load(b, partials, [arith.addi(b, base_i, c(wi * V + i), dt.index)])
                acc = arith.addf(b, acc, ld, dt.float32)
            sums.append(acc)
        scl = memref.load(b, scale, [c(0)])
        for r in range(hc):
            bse = memref.load(b, bias, [c(r)])
            gate = head_gate(b, sums[r], sums[4], scl, bse, cf(float(hc * h)),
                             cf(problem.norm_eps), cf(problem.hc_eps), cf(1.0))
            memref.store(
                b,
                gate,
                gates,
                [arith.addi(b, arith.muli(b, tx, c(hc), dt.index), c(r), dt.index)],
            )

    b.if_(is_t, compute_gates)
    gpu.barrier(b)
    pre = []
    for t in range(TB):
        row = []
        for r in range(hc):
            pv = memref.load(b, gates, [c(t * hc + r)])
            row.append(pv)
        pre.append(row)
    # ---- pass 2
    for dd in range(HC):
        d = arith.addi(b, arith.muli(b, tx, c(8), dt.index), c(dd * NT * 8), dt.index)
        for t in range(TB):
            xf = []
            for m_ in range(hc):
                xw = load_bf16_words(b, streams, [tokc[t], c(m_), d])
                xf.append([widen(b, xw[j // 2], j % 2) for j in range(8)])
            outs = [weighted_sum(b, pre[t], [row[j] for row in xf]) for j in range(8)]
            vo = vector.from_elements(b, outs, dt.vector([8], dt.bfloat16))
            ok = arith.cmpi(b, arith.ICmp.ULT, toks[t], c(T), dt.index)
            b.if_(ok, lambda: vector.store(b, vo, output, [toks[t], d], dt.vector([8], dt.bfloat16), alignment=16))
