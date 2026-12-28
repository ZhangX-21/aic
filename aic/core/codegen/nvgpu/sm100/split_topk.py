"""Split-feature routing with FP32 bias and stable warp selection.

Small batches share scores, scales and biased choices between scoring warps.
Large batches keep a row in one warp and reload only the winning logits.
"""

from dataclasses import dataclass

from aic.core.codegen.dtypes import SHARED_PTR, bfloat16, float32, float32x4, index, int32, vector as vector_type
from aic.core.codegen.layout import strides
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.nvgpu.common.memory import load_aligned_shared, store_aligned_shared
from aic.core.dialects import arith, gpu, memref, nvvm, vector
from aic.core.dialects.arith import FCmp, ICmp
from aic.core.errors import PolyUnsupported
from aic.sched.nvgpu.target import NvidiaTarget

from aic.problems.split_topk import SplitTopKProblem
from aic.sched.nvgpu.sm100.split_topk import SplitTopKSchedule, split_topk_schedule


@dataclass(frozen=True)
class SplitTopKPlan:
    problem: SplitTopKProblem
    schedule: SplitTopKSchedule
    shared_bytes: int
    vectorized: bool
    grid: tuple[int, int, int]
    block: tuple[int, int, int]


def lower_split_topk(problem, schedule, arrays, chip="sm_100a"):
    lg, bs, sc, pd, wo, io, ro = arrays
    E = problem.experts
    warps = schedule.warps
    if (type(warps) is not int or type(schedule.vectorized) is not bool or type(schedule.cooperative) is not bool
            or not 0 < problem.tokens <= 2147483647 or E not in (256, 512) or not 1 <= problem.k <= 12
            or not 1 <= warps <= 32 or schedule.shortlist != min(problem.k, 8)):
        raise PolyUnsupported("invalid split_topk schedule")
    if not NvidiaTarget(chip).is_sm100:
        raise PolyUnsupported("split_topk requires SM100 warp floating point reductions")
    t, k = problem.tokens, problem.k
    shapes = [(t, 2 * E), (E,), (E,), (1,), (t, k), (t, k), (t, E)]
    types = [bfloat16, float32, float32, int32, float32, int32, float32]
    for array, shape, dtype in zip(arrays, shapes, types, strict=True):
        if tuple(array.shape) != shape or array.dtype != dtype:
            raise PolyUnsupported("unsupported split_topk shape or dtype")
    if strides(wo) != [k, 1] or strides(io) != [k, 1]:
        raise PolyUnsupported("split_topk needs dense winner outputs")
    ls = strides(lg)
    ros = strides(ro)
    if (ls[0] < 2 * E or ls[-1] != 1 or ls[0] % 8 or lg.align < 16 or bs.align < 16
            or strides(bs)[-1] != 1 or strides(sc)[-1] != 1 or ros != [E, 1] or ro.align < 16):
        raise PolyUnsupported("split_topk needs unit-stride rows with 16-byte aligned row starts")
    if schedule.cooperative and (warps != 4 or E != 512):
        raise PolyUnsupported("cooperative split_topk scores four experts per thread")
    rows = 1 if schedule.cooperative else warps
    shared_bytes = 3 * E * 4 if schedule.cooperative else 0
    return SplitTopKPlan(problem, schedule, shared_bytes, schedule.vectorized,
                         (-(-t // rows), 1, 1), (32 * warps, 1, 1))


def gen_split_topk(prog, m, idx=0, chip="sm_100a"):
    arrays = m["arrays"]
    T, E2 = arrays[0].shape
    problem = SplitTopKProblem(T, E2 // 2, m["k"], m["renorm"])
    plan = lower_split_topk(problem, split_topk_schedule(problem), arrays, chip)
    return emit_split_topk(prog, arrays, idx, plan)


def emit_split_topk(prog, arrays, idx, plan):
    from aic.core.codegen.nvgpu.spec import KernelSpec, kernel_symbol

    lg, bs, sc, pd, wo, io, ro = arrays
    T, E = plan.problem.tokens, plan.problem.experts
    K, renorm = plan.problem.k, plan.problem.renormalize
    NJ = E // 256
    tys = [a.mr() for a in (lg, bs, sc, pd, wo, io, ro)]
    b = KernelBuilder(tys)
    m_lg, m_bs, m_sc, m_pd, m_wo, m_io, m_ro = zip(b.args, b.arg_types, strict=True)
    c = b.index
    ci = b.i32
    cf = b.f32

    def sel(cond, x, y, ty):
        return arith.select(b, cond, x, y, ty)

    def redux_max(v):
        return nvvm.redux_sync(b, nvvm.ReductionKind.FMAX, v, ci(-1), float32)

    def redux_i32(kind, v):
        return nvvm.redux_sync(b, kind, v, ci(-1), int32)

    block_x = b.block_x_index()
    thread_x = b.thread_x_index()
    lane = arith.remui(b, thread_x, 32, index)
    warp = arith.divui(b, thread_x, 32, index)
    cooperative = plan.schedule.cooperative
    tok = block_x if cooperative else arith.addi(b, arith.muli(b, block_x, plan.schedule.warps, index), warp, index)

    smem = plan.shared_bytes
    if smem:
        base_ptr = b.smem_ptr(smem)

        def address(i):
            offset = arith.muli(b, arith.cast(b, i, int32), 4, int32)
            return b.gep(base_ptr, offset, int32, SHARED_PTR)

    def token():
        padv = memref.load(b, m_pd, [c(0)])
        log2e = cf(1.4426950408889634)
        zero = cf(0.0)
        one = cf(1.0)
        ninf = cf(float("-inf"))

        def paired_score(left, right):
            # Identical rounding for the vector scan and the winner reload.
            def sigmoid(value):
                x = arith.extf(b, value, bfloat16, float32)
                exponent = arith.mulf(b, arith.subf(b, zero, x, float32), log2e, float32)
                denominator = arith.addf(b, nvvm.ex2(b, exponent, float32), one, float32)
                return nvvm.divf(b, one, denominator, float32, full=True)

            return arith.addf(b, sigmoid(left), sigmoid(right), float32)

        def read_group(source, prefix, start, width, dtype, alignment=16):
            if not plan.vectorized or (dtype == float32 and alignment < 4 * width):
                return [memref.load(b, source, [*prefix, arith.addi(b, start, i, index)]) for i in range(width)]
            ty = vector_type(width, dtype)
            values = vector.load(b, source, [*prefix, start], ty, alignment=alignment)
            return [vector.extract(b, values, [i], ty, dtype) for i in range(width)]

        lane8 = arith.muli(b, lane, 8, index)
        choice = []
        width = 4 if cooperative else 8
        for j in range(1 if cooperative else NJ):
            col = arith.muli(b, thread_x, 4, index) if cooperative else arith.addi(b, lane8, 256 * j, index)
            left = read_group(m_lg, [tok], col, width, bfloat16, 2 * width)
            right = read_group(m_lg, [tok], arith.addi(b, col, E, index), width, bfloat16, 2 * width)
            for offset in range(0, width, 4):
                start = arith.addi(b, col, offset, index)
                bias = read_group(m_bs, [], start, 4, float32)
                if cooperative:
                    factors = read_group(m_sc, [], start, 4, float32, min(sc.align, 16))
                scores = [paired_score(left[i], right[i]) for i in range(offset, offset + 4)]
                adjusted = [arith.addf(b, x, y, float32) for x, y in zip(scores, bias, strict=True)]
                if cooperative:
                    for plane, values in enumerate((scores, factors, adjusted)):
                        ptr = address(arith.addi(b, start, plane * E, index))
                        store_aligned_shared(b, vector.from_elements(b, values, float32x4), ptr, float32x4)
                else:
                    choice.extend(adjusted)
                if plan.vectorized:
                    values = vector.from_elements(b, scores, float32x4)
                    vector.store(b, values, m_ro, [tok, start], float32x4, alignment=16)
                else:
                    for i, value in enumerate(scores):
                        memref.store(b, value, m_ro, [tok, arith.addi(b, start, i, index)])

        def select_winners():
            ids_s = []
            for j in range(NJ):
                col = arith.addi(b, lane8, 256 * j, index)
                if cooperative:
                    for off in (0, 4):
                        ptr = address(arith.addi(b, col, 2 * E + off, index))
                        values = load_aligned_shared(b, ptr, float32x4)
                        choice.extend(vector.extract(b, values, [i], float32x4, float32) for i in range(4))
                base = arith.cast(b, col, int32)
                ids_s.extend(arith.addi(b, base, i, int32) for i in range(8))
            S = len(choice)

            # Sort each contiguous eight-expert group independently. Strict
            # insertion leaves smaller expert IDs first within a tied group.
            list_size = plan.schedule.shortlist

            def candidates(slots):
                av, ai = [], []
                for slot in slots:
                    value, expert = choice[slot], ids_s[slot]
                    higher = [arith.cmpf(b, FCmp.OGT, value, old, float32) for old in av]
                    nv, ni = [], []
                    for q in range(min(list_size, len(av) + 1)):
                        v, i = value, expert
                        if q < len(av):
                            v = sel(higher[q], value, av[q], float32)
                            i = sel(higher[q], expert, ai[q], int32)
                        if q:
                            v = sel(higher[q - 1], av[q - 1], v, float32)
                            i = sel(higher[q - 1], ai[q - 1], i, int32)
                        nv.append(v)
                        ni.append(i)
                    av, ai = nv, ni
                return av, ai

            def advance(av, ai, W):
                hit = arith.cmpi(b, ICmp.EQ, ai[0], W, int32)
                nvv = []
                nii = []
                for q in range(list_size):
                    nvv.append(sel(hit, av[q + 1] if q + 1 < list_size else ninf, av[q], float32))
                    nii.append(sel(hit, ai[q + 1] if q + 1 < list_size else ci(E), ai[q], int32))
                return nvv, nii

            groups = [candidates(range(i, i + 8)) for i in range(0, S, 8)]
            win_ids = []
            for _ in range(K):
                av, ai = groups[0]
                score, expert = av[0], ai[0]
                if len(groups) == 2:
                    other_scores, other_ids = groups[1]
                    better = arith.cmpf(b, FCmp.OGT, other_scores[0], score, float32)
                    expert = sel(better, other_ids[0], expert, int32)
                    score = arith.maxnumf(b, other_scores[0], score, float32)
                maximum = redux_max(score)
                matches = arith.cmpf(b, FCmp.OEQ, score, maximum, float32)
                W = redux_i32(nvvm.ReductionKind.MIN, sel(matches, expert, ci(E), int32))
                groups = [advance(values, ids, W) for values, ids in groups]
                win_ids.append(W)
            # Lane k writes winner k. The XOR sum matches the zero-padded 16-lane library tree.
            l32 = arith.cast(b, lane, int32)
            my_id = ci(0)
            for k in range(K - 1, -1, -1):
                l32_eq_k = arith.cmpi(b, ICmp.EQ, l32, k, int32)
                my_id = sel(l32_eq_k, win_ids[k], my_id, int32)
            # Never index logits or scales with the empty shortlist sentinel.
            missing = arith.cmpi(b, ICmp.EQ, my_id, E, int32)
            my_id = sel(missing, ci(0), my_id, int32)
            ix = arith.cast(b, my_id, index)

            if cooperative:
                mine = load_aligned_shared(b, address(my_id), float32)
                factor = load_aligned_shared(b, address(arith.addi(b, my_id, E, int32)), float32)
            else:
                second = arith.addi(b, ix, E, index)
                mine = paired_score(memref.load(b, m_lg, [tok, ix]), memref.load(b, m_lg, [tok, second]))
                factor = memref.load(b, m_sc, [ix])
            l32_slt_k = arith.cmpi(b, ICmp.SLT, l32, K, int32)
            my_w = sel(l32_slt_k, mine, zero, float32)
            if renorm:
                den = my_w
                for off in (8, 4, 2, 1):
                    den_shuffle = gpu.shuffle(b, gpu.ShuffleMode.XOR, den, ci(off), ci(32), float32)
                    den = arith.addf(b, den, den_shuffle[0], float32)
                den_une_zero = arith.cmpf(b, FCmp.UNE, den, zero, float32)
                dd = sel(den_une_zero, den, one, float32)        # a zero sum counts as 1
                my_w = nvvm.divf(b, my_w, dd, float32, full=True)
            out_w = arith.mulf(b, my_w, factor, float32)
            tok_i32 = arith.cast(b, tok, int32)
            inb = arith.cmpi(b, ICmp.SLT, tok_i32, padv, int32)
            oid = sel(inb, my_id, ci(-1), int32)

            def store():
                memref.store(b, out_w, m_wo, [tok, lane])
                memref.store(b, oid, m_io, [tok, lane])
            b.if_(arith.cmpi(b, ICmp.ULT, lane, K, index), store)

        if cooperative:
            # One block owns the entire row. All four warps publish before warp zero reads.
            nvvm.barrier(b)
            b.if_(arith.cmpi(b, ICmp.EQ, warp, 0, index), select_winners)
        else:
            select_winners()
    b.if_(arith.cmpi(b, ICmp.ULT, tok, T, index), token)
    symbol = kernel_symbol(idx) + "_split_topk"
    return KernelSpec(symbol, b.func(symbol), [lg, bs, sc, pd, wo, io, ro], plan.grid, plan.block, prog.stmts[0], smem=smem)
