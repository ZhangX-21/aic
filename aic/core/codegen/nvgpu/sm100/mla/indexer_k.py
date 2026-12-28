"""SM100 LayerNorm, NeoX rotation, Hadamard and paged FP8 store for MLA keys."""
from aic.core.codegen.dtypes import (
    GLOBAL_PTR, bfloat16, bfloat16x4, float32, float32x4, int16x2, int32, int64, vector as vector_type,
)
from aic.core.codegen.nvgpu.common.indexer import indexer_transform, pack_indexer_codes
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.dialects import arith, math, nvvm, vector
from aic.core.dialects.arith import ICmp


def gen_indexer_k_kernel(plan, name=None):
    problem = plan.problem
    M, KS, EPS = problem.tokens, problem.stride, problem.eps
    paged = problem.page is not None
    name = name or ("mla_indexer_k" if paged else "mla_indexer_k_prepare")
    if paged:
        PB = problem.page.bit_length() - 1
        PAGE_BYTES = 132 << PB
    b = KernelBuilder([GLOBAL_PTR] * 7)              # K, cache/codes, loc/scales, W, B, CS, POS
    K, CACHE, LOC, WT, BS, CS, POS = b.args
    i32 = b.i32
    f = b.f32
    thread_x = b.read_thread_x()
    lane = arith.andi(b, thread_x, 31, int32)
    block_x = b.read_block_x()
    block_x_offset = arith.muli(b, block_x, plan.warps, int32)
    thread_id_high = arith.shrui(b, thread_x, 5, int32)
    row = arith.addi(b, block_x_offset, thread_id_high, int32)

    def bfly(v, d):
        return nvvm.shfl_sync(b, nvvm.ShflKind.BFLY, i32(-1), v, i32(d), i32(31), float32)

    def vf(v, n=4):
        return [vector.extract(b, v, [k], vector_type(n, float32), float32) for k in range(n)]

    def body():
        lane_i64 = arith.cast(b, lane, int64)
        lane16 = arith.muli(b, lane_i64, 16, int64)
        row_i64 = arith.cast(b, row, int64)
        row_offset = arith.muli(b, row_i64, KS * 2, int64)
        lane_offset = arith.muli(b, lane_i64, 8, int64)
        ia_base = arith.addi(b, row_offset, lane_offset, int64)
        ia = b.gep(K, ia_base)
        row_offset = arith.muli(b, row_i64, 8, int64)
        pos_ptr = b.gep(POS, row_offset)
        pos = b.ld(pos_ptr, int64)
        pos_shifted = arith.shli(b, pos, 32, int64)
        pos_high = arith.shrsi(b, pos_shifted, 24, int64)
        ca = b.gep(CS, pos_high)        # the int32 position * 256 bytes
        nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)
        if paged:
            sp = b.ld(b.gep(LOC, row_offset), int64)
        xs = b.ld(ia, bfloat16x4, alignment=8)
        wt_ptr = b.gep(WT, lane16)
        gm = vf(b.ld(wt_ptr, float32x4, alignment=16))
        bs_ptr = b.gep(BS, lane16)
        bt = vf(b.ld(bs_ptr, float32x4, alignment=16))
        rope_lane = arith.cmpi(b, ICmp.ULE, lane, 15, int32)
        # (a branch, as nvcc's: in one block with the rest ptxas issues the gamma / beta loads after the reductions)
        lane_masked = arith.andi(b, lane, 7, int32)
        lane_i64 = arith.cast(b, lane_masked, int64)
        lane_offset = arith.muli(b, lane_i64, 16, int64)
        la = b.gep(ca, lane_offset)
        cs, sn = map(vf, b.if_(rope_lane, lambda: [b.ld(la, float32x4, off, alignment=16) for off in (0, 128)],
                               lambda: [b.dense(0.0, float32x4)] * 2, result_types=[float32x4] * 2))
        d = [arith.extf(b, x, bfloat16, float32) for x in (vector.extract(b, xs, [k], bfloat16x4, bfloat16) for k in range(4))]
        # LayerNorm: the sum chain from 0, butterfly; the variance chain (fma) from 0, butterfly
        sm = arith.addf(b, d[0], f(0.0), float32)
        for x in d[1:]:
            sm = arith.addf(b, sm, x, float32)
        for s in (16, 8, 4, 2, 1):
            sm_bfly = bfly(sm, s)
            sm = arith.addf(b, sm, sm_bfly, float32)
        mean = arith.mulf(b, sm, f(1.0 / 128), float32)
        c = [arith.subf(b, x, mean, float32) for x in d]
        var = f(0.0)
        for x in c:
            var = math.fma(b, x, x, var, float32)
        for s in (16, 8, 4, 2, 1):
            var_bfly = bfly(var, s)
            var = arith.addf(b, var, var_bfly, float32)
        var_acc = math.fma(b, var, f(1.0 / 128), f(EPS), float32)
        inv = nvvm.rsqrt(b, var_acc, float32)

        def compute_y(i):
            inv_times_c = arith.mulf(b, inv, c[i], float32)
            return math.fma(b, gm[i], inv_times_c, bt[i], float32)

        y = [compute_y(i) for i in range(4)]
        q, sc, rc = indexer_transform(b, lane, rope_lane, y, cs, sn, round_bf16=True)
        if paged:
            sp_high = arith.shrsi(b, sp, PB, int64)
            page_bytes_offset = arith.muli(b, sp_high, PAGE_BYTES, int64)
            pg = b.gep(CACHE, page_bytes_offset)     # page = loc >> PB
            sp_shifted = arith.shli(b, sp, 7, int64)
            sp_masked = arith.andi(b, sp_shifted, (128 << PB) - 128, int64)
            slot = b.gep(pg, sp_masked)                      # + (loc & (page_size - 1)) * 128
        else:
            slot = b.gep(CACHE, arith.muli(b, row_i64, 128, int64))

        codes_vec = pack_indexer_codes(b, q, rc)
        lane_i64 = arith.cast(b, lane, int64)
        lane_offset = arith.muli(b, lane_i64, 4, int64)
        slot_ptr = b.gep(slot, lane_offset)
        b.st(codes_vec, slot_ptr, int16x2, alignment=4)
        if paged:
            sp_scaled = arith.shli(b, sp, 2, int64)
            sp_masked = arith.andi(b, sp_scaled, 4 * (1 << PB) - 4, int64)
            sp_index = arith.addi(b, sp_masked, 128 << PB, int64)
            scale_at = b.gep(pg, sp_index)   # + (loc & (page_size - 1)) * 4 after the codes
        else:
            scale_at = b.gep(LOC, arith.muli(b, row_i64, 4, int64))
        b.if_(arith.cmpi(b, ICmp.EQ, lane, 0, int32), lambda: b.st(sc, scale_at, float32))
    if plan.tail:
        b.if_(arith.cmpi(b, ICmp.ULT, row, M, int32), body)
    else:
        body()
    return name, b.func(name, max_threads=plan.threads)
