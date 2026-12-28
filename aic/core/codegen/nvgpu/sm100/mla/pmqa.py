"""Paged MQA with either a short cp.async pipeline or persistent warp-specialized TMA."""
from aic.core.codegen.dtypes import (
    GENERIC_PTR, GLOBAL_PTR, SHARED_PTR, float32, float32x2, float32x4, int1, int32, int64, vector as vector_type,
)
from aic.core.codegen.nvgpu.common.intrinsics import fma_f32x2
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.nvgpu.common.memory import byte_offset
from aic.core.codegen.nvgpu.sm100.attention import smem_desc
from aic.core.codegen.nvgpu.sm100.tcgen05_gemm_ops import tile_base, allocate_tmem, deallocate_tmem, tmem_ptr_from_column
from aic.core.dialects import arith, llvm, math, nvvm, vector
from aic.core.dialects.arith import ICmp

BM = 128
BN = 64
TILE = BM * 128                    # one key tile: 128 keys x 128 e4m3 bytes, 128 B swizzled K-major
IDESC = (1 << 4) | ((BN >> 3) << 17) | ((BM >> 4) << 24)
HI = (1 << 16) | ((1024 >> 4) << 32) | (1 << 46) | (2 << 61)


def cta_tiles(b, CTX, T, C):
    """Return row length, tiles per CTA and the first key of this CTA."""
    block_x = b.read_block_x()
    block_y = b.read_block_y()
    nid_offset = arith.muli(b, block_y, 4, int32)
    ctx_ptr = b.gep(CTX, nid_offset, int32)
    ctx = b.ld(ctx_ptr, int32)
    ctx_index = arith.addi(b, ctx, BM - 1, int32)
    ctx_high = arith.shrui(b, ctx_index, 7, int32)
    ctx_index_2 = arith.addi(b, ctx_high, C - 1, int32)
    tn = arith.divui(b, ctx_index_2, C, int32)
    tn_clamped = arith.maxui(b, tn, 1, int32)
    tn = arith.minui(b, tn_clamped, T, int32)
    cb_offset = arith.muli(b, block_x, tn, int32)
    return (ctx, tn, arith.shli(b, cb_offset, 7, int32))


def pairs(b, v, n):
    """the n / 2 lane pairs (vector<2xf32>) of the vector<n x f32> v"""
    return [vector.shuffle(b, v, v, [2 * k, 2 * k + 1], vector_type(n, float32)) for k in range(n // 2)]


def head_sum(b, columns, weights, *, paired_relu, free=None):
    """Preserve four FMA chains. The factor of two can be applied to scores or weights."""
    acc = [b.dense(0.0, float32x2)] * 2
    scores = []
    for column in columns:
        ptr = tmem_ptr_from_column(b, column)
        scores.append(nvvm.tcgen05_ld(b, ptr, nvvm.Tcgen05LdStShape.SHAPE_32X32B, vector_type(32, int32)))
    nvvm.tcgen05_wait(b, nvvm.Tcgen05WaitKind.LOAD)
    # After the TMEM load wait the scores live in registers. All 128
    # consumers release the slot before the independent FMA chains.
    if free is not None:
        nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.BEFORE_THREAD_SYNC)
        nvvm.mbarrier_arrive(b, free)
    for h, s in enumerate(scores):
        s_bits = arith.bitcast(b, s, vector_type(32, int32), vector_type(32, float32))
        ty = vector_type(32, float32)
        if paired_relu:
            s = arith.addf(b, s_bits, math.absf(b, s_bits, ty), ty)
        else:
            s = arith.maxnumf(b, s_bits, b.dense(0.0, ty), ty)
        w = weights(h)
        for k, pair in enumerate(pairs(b, s, 32)):
            acc[k % 2] = fma_f32x2(b, pair, w[k], acc[k % 2])
    s2 = arith.addf(b, acc[0], acc[1], float32x2)          # (c0 + c2, c1 + c3)
    value_sum = arith.addf(b, *(vector.extract(b, s2, [k], float32x2, float32) for k in range(2)), float32)
    return arith.mulf(b, value_sum, b.f32(0.5), float32)


def mma_tile(b, tmem_column, a, db):
    """the 4 tcgen05.mma (K = 32 each, the descriptors advance 32 bytes) of the key tile with descriptor `a` against the q tile into the accumulator at tmem_column"""
    for jj in range(4):
        tmem_column_ptr = tmem_ptr_from_column(b, tmem_column)
        a_index = arith.addi(b, a, 2 * jj, int64)
        db_index = arith.addi(b, db, 2 * jj, int64)
        nvvm.tcgen05_mma(b, tmem_column_ptr, a_index, db_index, b.i32(IDESC), b.const(int(jj > 0), int1), nvvm.Tcgen05MMAKind.F8F6F4,
                         nvvm.CTAGroup.CTA_1)


def gen_pmqa_kernel(plan, name="mla_pmqa"):
    PB = 64 * 132
    BTS = plan.problem.table_stride
    OS = plan.problem.out_stride
    T = plan.tiles
    C = plan.ctas
    Q_OFF, BAR_OFF, SLOT_OFF, WS_OFF, SMEM = plan.query, plan.barrier, plan.slot, plan.weights, plan.smem
    b = KernelBuilder([GLOBAL_PTR] * 6 + ([GENERIC_PTR] if plan.persistent else []))
    Q, KV, W, CTX, BT, OUT, *descriptors = b.args
    i32 = b.i32
    lt = lambda x, y: arith.cmpi(b, ICmp.ULT, x, y, int32)
    thread_x = b.read_thread_x()
    block_y = b.read_block_y()
    base = tile_base(b, SMEM)
    sh = lambda offset: b.gep(base, offset, int32, pointer_type=SHARED_PTR)
    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)
    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)
    if plan.persistent:
        maps, = descriptors
        READY, DONE, FREE = plan.barriers
        ctx0 = b.ld(b.gep(CTX, arith.muli(b, block_y, 4, int32), int32), int32)
        kbase0 = arith.muli(b, b.read_block_x(), BM, int32)
    else:
        ctx0, tn, kbase0 = cta_tiles(b, CTX, T, C)

    def body():
        if plan.persistent:
            ctx = ctx0
        else:
            tn_shifted = arith.shli(b, tn, 7, int32)
            ctx_base = arith.addi(b, tn_shifted, kbase0, int32)
            ctx = arith.minui(b, ctx0, ctx_base, int32)     # from here the end of this CTA's keys

        def pages(kb, count):
            """Load only the page IDs needed by this block."""
            nid_offset = arith.muli(b, block_y, BTS, int32)
            kb_high = arith.shrui(b, kb, 6, int32)
            ba_base = arith.addi(b, nid_offset, kb_high, int32)
            nid_offset_2 = byte_offset(b, ba_base, 4)
            ba = b.gep(BT, nid_offset_2)
            out = []
            for j in range(count):
                key = arith.addi(b, kb, BM * j, int32)

                def compute_ld_if(h):
                    key_index = arith.addi(b, key, 64 * h, int32)
                    key_lt = lt(key_index, ctx)
                    ba_ptr = b.gep(ba, 8 * j + 4 * h)
                    return b.ld_if(key_lt, ba_ptr)

                out.append([compute_ld_if(h) for h in range(2)])
            return out

        if not plan.persistent:
            # 8 lanes cover the 128 bytes of a row (chunk ch = t & 7, row r0 = t >> 3), the chunk goes to ch ^ (row & 7)
            ch = arith.andi(b, thread_x, 7, int32)
            r0 = arith.shrui(b, thread_x, 3, int32)
            r0_offset = arith.muli(b, r0, 128, int32)
            r0_masked = arith.andi(b, r0, 7, int32)
            ch_xor = arith.xori(b, ch, r0_masked, int32)
            ch_scaled = arith.shli(b, ch_xor, 4, int32)
            dd = arith.addi(b, r0_offset, ch_scaled, int32)
            r0_i64 = arith.cast(b, r0, int64)
            r0_offset = arith.muli(b, r0_i64, 128, int64)
            ch_i64 = arith.cast(b, ch, int64)
            ch_offset = arith.muli(b, ch_i64, 16, int64)
            row16 = arith.addi(b, r0_offset, ch_offset, int64)

        def page_at(pg):
            return [b.gep(KV, byte_offset(b, p, PB)) for p in pg]

        def load_scale(kb, koff, pg):
            """the key scale of this thread's key of the tile at key kb + koff (pages pg)"""
            pa = page_at(pg)
            thread_id_uge_64 = arith.cmpi(b, ICmp.UGE, thread_x, 64, int32)
            pk = arith.select(b, thread_id_uge_64, pa[1], pa[0], GLOBAL_PTR)
            thread_id_masked = arith.andi(b, thread_x, 63, int32)
            thread_id_i64 = arith.cast(b, thread_id_masked, int64)
            thread_id_offset = arith.muli(b, thread_id_i64, 4, int64)
            pk_ptr = b.gep(pk, thread_id_offset)
            sa = b.gep(pk_ptr, 8192)
            kb_index = arith.addi(b, kb, koff, int32)
            thread_id_index = arith.addi(b, kb_index, thread_x, int32)
            kb_lt = lt(thread_id_index, ctx)
            return b.ld_if(kb_lt, sa, float32)

        def load(j, kb, koff, pg):
            """the key tile at key kb + koff (pages pg) into stage j: one commit group"""
            pa = page_at(pg)
            kt = arith.addi(b, kb, koff, int32)
            for half in range(2):
                ga = b.gep(pa[half], row16)
                for jj in range(4):
                    row = 16 * (4 * half + jj)

                    def copy(row=row, ga=ga, jj=jj):
                        dd_index = arith.addi(b, dd, j * TILE + row * 128, int32)
                        dd_ptr = sh(dd_index)
                        ga_ptr = b.gep(ga, 16 * jj * 128)
                        return nvvm.cp_async_shared_global(b, dd_ptr, ga_ptr, 16, nvvm.LoadCacheModifierKind.CG)

                    kt_index = arith.addi(b, kt, half * 64, int32)
                    # A live page always contains all 64 keys, even at a partial tail.
                    b.if_(lt(kt_index, ctx), copy)
            nvvm.cp_async_commit_group(b)

        if not plan.persistent:
            pg = pages(kbase0, T)
            load(0, kbase0, 0, pg[0])
            nid_i64 = arith.cast(b, block_y, int64)
            nid_offset = arith.muli(b, nid_i64, BN * 128, int64)
            qa_base = arith.addi(b, nid_offset, row16, int64)
            qa = b.gep(Q, qa_base)
            for j in range(4):
                dd_index = arith.addi(b, dd, Q_OFF + 16 * j * 128, int32)
                dd_ptr = sh(dd_index)
                qa_ptr = b.gep(qa, 16 * j * 128)
                nvvm.cp_async_shared_global(b, dd_ptr, qa_ptr, 16, nvvm.LoadCacheModifierKind.CG)
            nvvm.cp_async_commit_group(b)          # (q rides in its own group: the first wait below takes both)

        def alloc():
            slot_off_ptr = sh(SLOT_OFF)
            allocate_tmem(b, slot_off_ptr, plan.columns, nvvm.CTAGroup.CTA_1)
        b.if_(lt(thread_x, i32(32)), alloc)
        leader = arith.cmpi(b, ICmp.EQ, thread_x, 0, int32)

        def init():
            if plan.persistent:
                for j in range(T):
                    for base_off, count in ((READY, 1), (DONE, 1), (FREE, 128)):
                        nvvm.mbarrier_init(b, sh(base_off + j * 8), i32(count))
            else:
                for k in range(2):
                    value_ptr = sh(BAR_OFF + 8 * k)
                    nvvm.mbarrier_init(b, value_ptr, i32(1))
            nvvm.fence_mbarrier_init(b)
        b.if_(leader, init)
        # the weights, doubled (relu(s) * 2 w == (s + |s|) * w, exactly), to shared memory
        has_w = lt(thread_x, i32(BN))
        nid_offset = arith.muli(b, block_y, BN, int32)
        wv_base = arith.addi(b, nid_offset, thread_x, int32)
        nid_i64 = arith.cast(b, wv_base, int64)
        nid_offset_2 = arith.muli(b, nid_i64, 4, int64)
        w_ptr = b.gep(W, nid_offset_2)
        wv = b.ld_if(has_w, w_ptr, float32)
        if not plan.persistent:
            wv = arith.addf(b, wv, wv, float32)

        def emit_st():
            thread_id_scaled = arith.shli(b, thread_x, 2, int32)
            ws_off_index = arith.addi(b, thread_id_scaled, WS_OFF, int32)
            thread_id_ptr = sh(ws_off_index)
            return b.st(wv, thread_id_ptr, float32, pointer_type=SHARED_PTR)

        b.if_(has_w, emit_st)
        da = smem_desc(b, base, 0, HI)
        db = smem_desc(b, base, Q_OFF, HI)
        thread_id_high = arith.shrui(b, thread_x, 5, int32)
        ta = arith.shli(b, thread_id_high, 21, int32)
        def wq(off):
            wq_ptr = sh(WS_OFF + off)
            return pairs(b, b.ld(wq_ptr, float32x4, alignment=16, pointer_type=SHARED_PTR), 4)

        if plan.persistent:
            # One producer and one MMA warp feed four consumer warps.
            # A slot can be recycled only after all 128 consumers release it.
            nvvm.fence_proxy(b, nvvm.ProxyKind.ASYNC_SHARED, space=nvvm.SharedSpace.SHARED_CTA)
            nvvm.barrier(b)
            remaining = arith.subi(b, ctx, kbase0, int32)
            iterations = arith.divui(b, arith.addi(b, remaining, BM * C - 1, int32), BM * C, int32)
            tmem = b.ld(sh(SLOT_OFF), int32, pointer_type=SHARED_PTR)

            def step(j):
                slot = arith.andi(b, j, 3, int32)
                off = arith.shli(b, slot, 3, int32)
                phase = arith.andi(b, arith.shrui(b, j, 2, int32), 1, int32)
                kb = arith.addi(b, kbase0, arith.muli(b, j, BM * C, int32), int32)

                def at(o):
                    return sh(arith.addi(b, off, o, int32))
                return slot, phase, kb, at(READY), at(DONE), at(FREE)

            def produce(j):
                slot, phase, kb, ready, done, free = step(j)
                pg = pages(kb, 1)[0]
                desc = llvm.ptrtoint(b, maps, GENERIC_PTR, int64)
                start = llvm.ptrtoint(b, base, SHARED_PTR, int32)
                first = arith.cmpi(b, ICmp.EQ, j, 0, int32)
                size = arith.select(b, first, i32(TILE + 8192), i32(TILE), int32)
                b.wait_parity(free, arith.xori(b, phase, 1, int32))
                nvvm.mbarrier_arrive_expect_tx(b, ready, size)

                def query():
                    b.tma_load(arith.addi(b, start, Q_OFF, int32), desc, ready,
                               [i32(0), arith.muli(b, block_y, 64, int32)])
                b.if_(first, query)
                for h, page in enumerate(pg):
                    dest = arith.addi(b, start, arith.muli(b, slot, TILE, int32), int32)
                    b.tma_load(arith.addi(b, dest, h * 8192, int32), arith.addi(b, desc, 128, int64), ready,
                               [i32(0), arith.muli(b, page, 66, int32)])

            def issue(j):
                slot, phase, kb, ready, done, free = step(j)
                b.wait_parity(ready, phase)
                nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC)
                col = arith.addi(b, tmem, arith.muli(b, slot, BN, int32), int32)
                keys = arith.addi(b, da, byte_offset(b, slot, TILE >> 4), int64)
                mma_tile(b, col, keys, db)
                nvvm.tcgen05_commit(b, done, group=nvvm.CTAGroup.CTA_1)

            def work(fn):
                if plan.unroll_producer and fn in (produce, issue):
                    for k in range(T):
                        b.if_(lt(i32(k), iterations), lambda: fn(i32(k)))
                    return
                b.for_(i32(0), iterations, i32(1), fn, ty=int32)

            b.if_(arith.cmpi(b, ICmp.EQ, thread_x, 128, int32), lambda: work(produce))
            b.if_(arith.cmpi(b, ICmp.EQ, thread_x, 160, int32), lambda: work(issue))

            def consumer():
                wp = [p for g in range(16) for p in wq(16 * g)]
                weights = lambda h: wp[16 * h:16 * h + 16]

                def consume(j):
                    slot, phase, kb, ready, done, free = step(j)
                    scale = load_scale(kb, 0, pages(kb, 1)[0])
                    b.wait_parity(done, phase)
                    nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC)
                    col_base = arith.addi(b, ta, tmem, int32)
                    col = arith.addi(b, col_base, arith.muli(b, slot, BN, int32), int32)
                    x = arith.mulf(b, head_sum(b, [col, arith.addi(b, col, 32, int32)], weights, paired_relu=True, free=free), scale, float32)
                    key = arith.addi(b, kb, thread_x, int32)
                    idx = arith.addi(b, arith.muli(b, block_y, OS, int32), key, int32)
                    b.st_if(lt(key, ctx), x, b.gep(OUT, byte_offset(b, idx, 4)))
                work(consume)
            b.if_(lt(thread_x, 128), consumer)
            nvvm.barrier(b)
        else:
            # Stage remaining tiles and scales.
            for j in range(1, T):
                load(j, kbase0, BM * j, pg[j])
            scale = [load_scale(kbase0, BM * j, pg[j]) for j in range(T)]
            def sync():
                nvvm.fence_proxy(b, nvvm.ProxyKind.ASYNC_SHARED, space=nvvm.SharedSpace.SHARED_CTA)
                nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.BEFORE_THREAD_SYNC)
                nvvm.barrier(b)
                nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC)
            nvvm.cp_async_wait_group(b, T - 1)
            sync()
            slot_off_ptr = sh(SLOT_OFF)
            tmem = b.ld(slot_off_ptr, int32, pointer_type=SHARED_PTR)

            wp = [p for g in range(16) for p in wq(16 * g)]
            weights = lambda h: wp[16 * h:16 * h + 16]

            def mma(stage):
                mma_tile(b, arith.addi(b, tmem, stage % 2 * BN, int32), arith.addi(b, da, stage * (TILE >> 4), int64), db)
                value_ptr = sh(BAR_OFF + 8 * (stage % 2))
                nvvm.tcgen05_commit(b, value_ptr, group=nvvm.CTAGroup.CTA_1)
            b.if_(leader, lambda: mma(0))

            def tile(j):
                value_ptr = sh(BAR_OFF + 8 * (j % 2))
                b.wait_parity(value_ptr, i32(j // 2 & 1))
                nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC)
                kb_index = arith.addi(b, kbase0, BM * (j + 1), int32)
                more = lt(kb_index, ctx)

                def issue():
                    nvvm.cp_async_wait_group(b, T - 2 - j)
                    sync()
                    b.if_(leader, lambda: mma(j + 1))
                if j + 1 < T:
                    b.if_(more, issue)
                col_base = arith.addi(b, ta, tmem, int32)
                col = arith.addi(b, col_base, j % 2 * BN, int32)
                col_plus_32 = arith.addi(b, col, 32, int32)
                x = arith.mulf(b, head_sum(b, [col, col_plus_32], weights, paired_relu=False), scale[j], float32)
                kb_index = arith.addi(b, kbase0, BM * j, int32)
                key = arith.addi(b, kb_index, thread_x, int32)
                key_lt = lt(key, ctx)
                nid_offset = arith.muli(b, block_y, OS, int32)
                key_index = arith.addi(b, nid_offset, key, int32)
                nid_offset_2 = byte_offset(b, key_index, 4)
                out_ptr = b.gep(OUT, nid_offset_2)
                b.st_if(key_lt, x, out_ptr)
                if j + 1 < T:
                    b.if_(more, lambda: tile(j + 1))

            tile(0)
            nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.BEFORE_THREAD_SYNC)
            nvvm.barrier(b)

        b.if_(lt(thread_x, i32(32)), lambda: deallocate_tmem(b, tmem, plan.columns, nvvm.CTAGroup.CTA_1))
    b.if_(lt(kbase0, ctx0), body)
    return name, b.func(name, max_threads=plan.block[0]), SMEM
