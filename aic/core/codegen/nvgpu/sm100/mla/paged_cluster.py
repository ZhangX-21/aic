from aic.core.codegen.dtypes import GLOBAL_PTR, SHARED_PTR, int1, int32, int32x2, int32x4
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.nvgpu.sm100.mla.paged_topk import MAXW as MAXV, Select, results, select_row
from aic.core.codegen.packing import words
from aic.core.dialects import arith, llvm, nvvm, vector
from aic.core.dialects.arith import ICmp

from .topk_lowering import (
    DSM_BYTES, G_H2, G_NS, G_NT, G_TIE, K, NBIN, NT, R2_OFF, REMOTE, ROW_COUNT,
    SCR_OFF, SEL_OFF, TIE, TIE_OFF, cluster_storage,
)

PS = 64
HIST_OFF = 0
CNT_S = SCR_OFF + 288 + 8
BASE_S = SCR_OFF + 288 + 16
BASE_T = SCR_OFF + 288 + 20
CNT_T = CNT_S + 4
G_COARSE = NBIN


def gen_select_kernel(cfg, name="mla_topk_split"):
    SS = cfg["SS"]
    PTS = cfg["PTS"]
    NI = cfg["NI"]
    NL = cfg["NL"]
    SPLIT = cfg["SPLIT"]
    distributed = cfg.get("DSM", False)
    peer_hist = cfg.get("PEER_HIST", False)
    if peer_hist and (not distributed or SPLIT != 4):
        raise ValueError("peer histogram requires four distributed blocks")
    full_tiles = cfg.get("FULL_TILES", False)
    if full_tiles and (not distributed or not cfg.get("INTERLEAVE") or cfg["W"] != SPLIT * NT * 16):
        raise ValueError("full tiles require four in-bounds vectors per thread")
    tie_off = R2_OFF - TIE * 8 if distributed else TIE_OFF
    h2 = G_COARSE + NBIN if distributed else G_H2
    h3 = h2 + NBIN
    V2MAX = cfg["V2MAX"]
    b = KernelBuilder([GLOBAL_PTR] * 5)                 # S, L, PT, OUT, SCRATCH
    S, L, PT, OUT, SCR = b.args
    block_x = b.read_block_x()
    block_y = b.read_block_y()
    shared, scratch_words = cluster_storage(distributed, peer_hist)
    smem_sel_ptr = b.smem_ptr(shared)
    s = Select(b, smem_sel_ptr, S, L, PT, OUT, block_y, SS, PTS, optimized=distributed)
    thread_id = s.thread_x
    ln = s.ln
    gb = s.at(SCR, block_y, scratch_words * 4)

    def gword(index, word=0):
        gb_at = s.at(gb, index, 4)
        return b.gep(gb_at, word * 4)      # the row scratch's u32 `word` + index

    first = arith.cmpi(s.b, ICmp.EQ, block_x, 0, int32)

    def red_global(cond, pointer, value):
        def add():
            llvm.atomicrmw(b, llvm.AtomicBinOp.ADD, pointer, value, llvm.AtomicOrdering.MONOTONIC, int32, GLOBAL_PTR,
                           syncscope=llvm.SyncScope.DEVICE)
        b.if_(cond, add)

    def cluster_sync():
        nvvm.cluster_arrive(b, aligned=True)
        nvvm.cluster_wait(b, aligned=True)

    def merge(off, word, *, registers=False):
        """the CTA's histogram at shared offset `off` added to the row's at scratch word `word` (one red per non-zero bin), a cluster barrier, the sum read
        back (each thread overwrites the bins it has just merged, so no barrier is needed before it), a barrier"""
        if peer_hist and word == 0:
            # The dedicated bins remain live until all remote readers finish.
            # Neither candidate staging nor a saturated recount aliases them.
            index = arith.subi(b, NT - 1, thread_id, int32)
            cluster_sync()
            addr = s.sh(arith.addi(b, arith.shli(b, index, 2, int32), DSM_BYTES, int32))
            parts = [b.ld(nvvm.mapa(b, addr, b.i32(j)), int32, pointer_type=nvvm.SHARED_CLUSTER)
                     for j in range(SPLIT)]
            left = arith.addi(b, parts[0], parts[1], int32)
            right = arith.addi(b, parts[2], parts[3], int32)
            return [arith.addi(b, left, right, int32)]
        bins = [arith.addi(b, thread_id, NT * i, int32) for i in range(1 if distributed and word == 0 else NBIN // NT)]
        for bn in bins:
            bn_scaled = arith.shli(b, bn, 2, int32)
            gv_base = arith.addi(b, bn_scaled, off, int32)
            gv = s.lds(gv_base)
            red_global(arith.cmpi(s.b, ICmp.NE, gv, 0, int32), gword(bn, word), gv)
        cluster_sync()
        if distributed and word == 0:
            index = arith.subi(b, NT - 1, thread_id, int32)
            return [b.ld(gword(index), int32, alignment=4)]
        if registers:
            # The cluster barrier completes all atomic updates. Read each aligned
            # group once in descending order directly into the threshold scan.
            first_bin = arith.subi(b, NBIN - 4, arith.muli(b, thread_id, 4, int32), int32)
            return words(b, b.ld(gword(first_bin, word), int32x4, alignment=16))[::-1]
        for bn in bins:
            bn_gword = gword(bn, word)
            bn_value = b.ld(bn_gword, int32, alignment=4,
                            ordering=llvm.AtomicOrdering.MONOTONIC, syncscope=llvm.SyncScope.DEVICE)
            bn_scaled = arith.shli(b, bn, 2, int32)
            off_index = arith.addi(b, bn_scaled, off, int32)
            s.sts(bn_value, off_index)
        nvvm.barrier(b)

    def publish(sure, ties, *, packed=True):
        """the cluster bases of this CTA's sure / tie ranges in the row's lists (reserved by thread 0), broadcast through shared memory"""
        leader = arith.cmpi(s.b, ICmp.EQ, thread_id, 0, int32)

        def compute_bases():
            if not distributed:
                def compute_base(w, n):
                    w_gword = gword(0, w)
                    return llvm.atomicrmw(b, llvm.AtomicBinOp.ADD, w_gword, n, llvm.AtomicOrdering.MONOTONIC, int32, GLOBAL_PTR,
                                          syncscope=llvm.SyncScope.DEVICE)
                return [compute_base(w, n) for w, n in ((G_NS, sure), (G_NT, ties))]
            if not packed:
                # Equal-key runs can span all 131392 columns. A packed
                # counter would let later CTAs reuse earlier output slots.
                def reserve(offset, count):
                    addr = nvvm.mapa(b, s.sh(ROW_COUNT + offset), b.i32(0))
                    return llvm.atomicrmw(b, llvm.AtomicBinOp.ADD, addr, count, llvm.AtomicOrdering.MONOTONIC,
                                          int32, nvvm.SHARED_CLUSTER)

                return [reserve(0, sure), reserve(4, ties)]

            dst = nvvm.mapa(b, s.sh(ROW_COUNT), b.i32(0))
            step = arith.ori(b, sure, arith.shli(b, ties, 16, int32), int32)
            old = llvm.atomicrmw(b, llvm.AtomicBinOp.ADD, dst, step, llvm.AtomicOrdering.MONOTONIC,
                                 int32, nvvm.SHARED_CLUSTER)
            return [arith.andi(b, old, 65535, int32), arith.shrui(b, old, 16, int32)]

        bases = b.if_(leader, compute_bases, lambda: [b.i32(0)] * 2, result_types=[int32] * 2)
        return bases, leader

    def broadcast(leader, bases):
        def put():
            s.sts(bases[0], BASE_S)
            s.sts(bases[1], BASE_T)
        b.if_(leader, put)
        nvvm.barrier(b)
        return s.lds(BASE_S), s.lds(BASE_T)

    def wide():
        # the CTAs of the cluster split the columns; each CTA keeps its chunk (at most LVC vectors of 4 scores per thread) in registers as keys, invalid positions
        # (past the chunk) key 0, which the passes skip
        LVC = -(-cfg["W"] // (SPLIT * 4 * NT))
        if distributed:
            span = NT * 4
            stride = span * SPLIT if cfg.get("INTERLEAVE") else span
            if stride != span:
                st = arith.muli(b, block_x, span, int32)
                en = ln
            else:
                ln_index = arith.addi(b, ln, SPLIT - 1, int32)
                ln_high = arith.shrui(b, ln_index, SPLIT.bit_length() - 1, int32)
                ln_index_2 = arith.addi(b, ln_high, 3, int32)
                ch = arith.andi(b, ln_index_2, -4, int32)
                st = arith.muli(b, block_x, ch, int32)
                en_base = arith.addi(b, st, ch, int32)
                en = arith.minui(b, en_base, ln, int32)

            def score_offset(off):
                tile, lane = divmod(off, span)
                return tile * stride + lane

            thread_id_scaled = arith.shli(b, thread_id, 2, int32)
            pos0 = arith.addi(b, thread_id_scaled, st, int32)

            # The wide branch requires ln > V2MAX. In a striped layout
            # this covers the first vector of every thread if stride <= V2MAX.
            first_full = stride != span and stride <= V2MAX

            def compute_raw(i):
                pos0_index = arith.addi(b, pos0, stride * i, int32)
                if full_tiles or (i == 0 and first_full):
                    return words(b, b.ld(s.at(s.srow, pos0_index, 4), int32x4, alignment=16))
                pos0_lt = arith.cmpi(s.b, ICmp.ULT, pos0_index, en, int32)
                srow_at = s.at(s.srow, pos0_index, 4)
                return b.ld_if(pos0_lt, srow_at, count=4)

            # Every warp samples the same prefix before masking. This only
            # centers the histogram. Saturated cutoffs use the full radix pass.
            shift = cfg.get("FINE_SHIFT", 15)
            if peer_hist and stride != span:
                sample = s.order_key(b.ld(s.at(s.srow, s.lane, 4), int32))
            else:
                sample4 = b.ld(s.at(s.srow, s.lane, 16), int32x4, alignment=16)
                k0, k1, k2, k3 = [s.order_key(x) for x in words(b, sample4)]
                sample = arith.maxui(b, arith.maxui(b, k0, k1, int32), arith.maxui(b, k2, k3, int32), int32)
            anchor = nvvm.redux_sync(b, nvvm.ReductionKind.UMAX, sample, b.i32(-1), int32)
            bias = arith.subi(b, arith.shrui(b, anchor, shift, int32), 810, int32)
            # Keep all exact cutoffs in the positive half of the key space.
            # Flipping only the sign bit is sufficient to order positive values.
            # Negative values and padding are below every exact cutoff.
            bias = arith.maxsi(b, bias, 1 << (31 - shift), int32)
            if peer_hist:
                s.sts(0, arith.addi(b, arith.shli(b, thread_id, 2, int32), DSM_BYTES, int32))
            # Each vector is contained within one page. Precompute its
            # physical base while fetching scores, after the dependency wait.
            pages = []
            if full_tiles:
                for i in range(LVC):
                    page = arith.addi(b, arith.shrui(b, pos0, 6, int32), i * stride // PS, int32)
                    val = b.ld(s.at(s.ptrow, page, 4), int32)
                    pages.append(arith.addi(b, arith.shli(b, val, 6, int32), arith.andi(b, pos0, PS - 1, int32), int32))
            raw = [compute_raw(i) for i in range(LVC)]
            # whole 128 B lines of the page table row only: the line of the last bytes would reach past the row
            thread_id_offset = arith.muli(b, thread_id, 128, int32)
            thread_id_index = arith.addi(b, thread_id_offset, 128, int32)

            def emit_prefetch():
                ptrow_at = s.at(s.ptrow, thread_id, 128)
                return nvvm.prefetch(b, ptrow_at, GLOBAL_PTR, level=nvvm.PrefetchCacheLevel.L2)

            # Full tiles already issued the page loads above.
            if not full_tiles:
                b.if_(arith.cmpi(s.b, ICmp.ULE, thread_id_index, ((cfg["W"] + 63) // 64) * 4, int32), emit_prefetch)
            b.if_(arith.cmpi(b, ICmp.EQ, thread_id, 0, int32), lambda: s.sts(b.dense(0, int32x2), ROW_COUNT, int32x2))
            nvvm.barrier(b)
            st_cmp = arith.cmpi(s.b, ICmp.UGE, st, en, int32)
            en_minus_st = arith.subi(b, en, st, int32)
            st_selected = s.sel(st_cmp, 0, en_minus_st)
            nv_base = arith.addi(b, st_selected, stride - 1, int32)
            nv = arith.shrui(b, nv_base, stride.bit_length() - 1, int32)      # the vectors of the chunk
            live = lambda i: arith.cmpi(s.b, ICmp.ULT, i, nv, int32)
            if NI or NL:
                # Only chunks touching the forced prefix or suffix need masking.
                # Unsigned subtraction also covers overlapping prefix and suffix.
                interior = arith.maxsi(b, arith.subi(b, ln, NI + NL, int32), 0, int32)

                def masked():
                    values = []
                    for i in range(LVC):
                        for j in range(4):
                            rel = arith.addi(b, pos0, stride * i + j - NI, int32)
                            forced = arith.cmpi(b, ICmp.UGE, rel, interior, int32)
                            values.append(s.sel(forced, 0x7F800000, raw[i][j]))
                    return values

                edge = s.any(arith.cmpi(b, ICmp.ULT, st, NI, int32),
                             arith.cmpi(b, ICmp.UGT, arith.addi(b, en, NL, int32), ln, int32))
                vals = b.if_(edge, masked, lambda: [x for v in raw for x in v], result_types=[int32] * (4 * LVC))
                raw = [vals[i:i + 4] for i in range(0, 4 * LVC, 4)]

            stripe = arith.andi(b, thread_id, 31 if stride != span else 255, int32) if cfg.get("STRIPE") else None

            def convert(i, keys, full=False):             # 1: the keys, a clipped histogram of ordered keys
                keys = list(keys)
                for jj in range(4):
                    k = arith.xori(b, raw[i][jj], -(2**31), int32)
                    if not full:
                        pe = arith.addi(b, pos0, stride * i + jj, int32)
                        k = s.sel(arith.cmpi(b, ICmp.UGE, pe, en, int32), 0x7fffffff, k)
                    fine = arith.subi(b, arith.shrui(b, k, shift, int32), bias, int32)
                    # Digits below 256 always trigger full_range if selected.
                    # Spread those updates across banks without changing the
                    # count above any exact cutoff.
                    low = stripe if stripe is not None else arith.shrui(b, k, 24, int32)
                    clipped = arith.maxsi(b, fine, low, int32)
                    k_high = arith.minsi(b, clipped, NT - 1, int32)
                    k_scaled = arith.shli(b, k_high, 2, int32)
                    if peer_hist:
                        k_scaled = arith.addi(b, k_scaled, DSM_BYTES, int32)
                    llvm.atomicrmw(b, llvm.AtomicBinOp.ADD, s.sh(k_scaled), b.i32(1), llvm.AtomicOrdering.MONOTONIC,
                                   int32, SHARED_PTR, syncscope=llvm.SyncScope.BLOCK)
                    keys[4 * i + jj] = k
                return keys

            def tile(i, state):
                if i == 0 and first_full:
                    return convert(i, state, True)
                if stride == span or (i + 1) * span * SPLIT > cfg["W"]:
                    return convert(i, state)
                whole = arith.cmpi(b, ICmp.UGE, st_selected, i * stride + span, int32)
                return b.if_(whole, lambda: convert(i, state, True), lambda: convert(i, state),
                             result_types=[int32] * len(state))

            def partial():
                return s.over(LVC, live, tile, [x for v in raw for x in v])

            if full_tiles:
                def complete():
                    state = [None] * (4 * LVC)
                    for i in range(LVC):
                        state = convert(i, state, True)
                    return state

                whole = arith.cmpi(b, ICmp.EQ, ln, cfg["W"], int32)
                keys = b.if_(whole, complete, partial, result_types=[int32] * (4 * LVC))
            else:
                keys = partial()
            if not peer_hist:
                nvvm.barrier(b)
            counts = merge(HIST_OFF, 0, registers=True)
            bin1, need1, n1 = s.find_bin(HIST_OFF, K, NT, counts)

            def full_range():
                # Saturation at either end requires the original high-bit pass.
                off = arith.shli(b, thread_id, 4, int32)
                s.sts(b.dense(0, int32x4), off, int32x4)
                nvvm.barrier(b)

                def count(k, offset, state):
                    high = arith.shrui(b, k, 20, int32)
                    s.red(arith.cmpi(b, ICmp.NE, k, 0, int32), arith.shli(b, high, 2, int32))
                    return state

                # Restore the full unsigned order on a saturated cutoff. This
                # maps the padding sentinel to zero before the recount.
                def restore(i, state):
                    state = list(state)
                    for j in range(4):
                        v = state[4 * i + j]
                        negative = arith.cmpi(b, ICmp.SGE, v, 0, int32)
                        state[4 * i + j] = s.sel(negative, arith.xori(b, v, 0x7fffffff, int32), v)
                    return state
                ordered = s.over(LVC, live, restore, keys)
                s.each(ordered, LVC, live, count, [])
                nvvm.barrier(b)
                coarse = merge(HIST_OFF, G_COARSE, registers=True)
                digit, need, total = s.find_bin(HIST_OFF, K, NBIN, coarse)
                lo = arith.shli(b, digit, 20, int32)
                return [lo, arith.ori(b, lo, 0xFFFFF, int32), need, total, *ordered]

            def fine_range():
                lo = arith.shli(b, arith.addi(b, bin1, bias, int32), shift, int32)
                return [lo, arith.ori(b, lo, (1 << shift) - 1, int32), need1, n1, *keys]

            exact = s.all(arith.cmpi(b, ICmp.UGE, bin1, 256, int32),
                          arith.cmpi(b, ICmp.ULT, bin1, NT - 1, int32))
            klo, khm, need1, n1, *keys = b.if_(exact, fine_range, full_range, result_types=[int32] * (4 + len(keys)))
            each = lambda step, state, live=live: s.each(keys, LVC, live, step, state)
            cs = arith.subi(b, K, need1, int32)
            n1_cmp = arith.cmpi(s.b, ICmp.UGT, n1, TIE, int32)
            bin1_cmp = arith.cmpi(s.b, ICmp.EQ, klo, 0, int32)
            slow = s.any(n1_cmp, bin1_cmp)      # more candidates than fit, or bin 0 (where the invalid key 0 lives)

            def direct_warps():
                # All 16 keys are live. There are exactly K hits across the
                # cluster, so no candidate storage or tie ranking is needed.
                hits = [arith.cmpi(b, ICmp.UGE, key, klo, int32) for key in keys]
                sizes = [s.sel(hit, 1, 0) for hit in hits]
                while len(sizes) > 1:
                    sizes = [arith.addi(b, x, y, int32) for x, y in zip(sizes[::2], sizes[1::2])]

                def reserve(count):
                    ptr = nvvm.mapa(b, s.sh(ROW_COUNT), b.i32(0))
                    return [llvm.atomicrmw(b, llvm.AtomicBinOp.ADD, ptr, count, llvm.AtomicOrdering.MONOTONIC,
                                           int32, nvvm.SHARED_CLUSTER)]

                pos = s.reserve_warp(sizes[0], reserve)
                # Finish all remote accesses before CTA zero can exit.
                cluster_sync()
                for j, hit in enumerate(hits):
                    pe = arith.addi(b, pages[j // 4], j % 4, int32)
                    s.store(hit, pos, pe)
                    pos = s.inc(hit, pos)

            def direct():
                # The whole cutoff bin fits. Stage only mapped positions.
                # At most K can belong to one CTA, including forced tokens.
                def put(k, off, state):
                    def insert():
                        pe = arith.addi(b, pages[off // span], off % span, int32)
                        idx = llvm.atomicrmw(b, llvm.AtomicBinOp.ADD, s.sh(CNT_S), b.i32(1),
                                             llvm.AtomicOrdering.MONOTONIC, int32, SHARED_PTR,
                                             syncscope=llvm.SyncScope.BLOCK)
                        s.sts(pe, arith.shli(b, idx, 2, int32))
                    b.if_(arith.cmpi(b, ICmp.UGE, k, klo, int32), insert)
                    return state

                each(put, [], None)
                nvvm.barrier(b)
                count = s.lds(CNT_S)
                bases, leader = publish(count, b.i32(0))
                items = []
                for i in range(K // NT):
                    idx = arith.addi(b, thread_id, i * NT, int32)
                    ok = arith.cmpi(b, ICmp.ULT, idx, count, int32)
                    pe = s.lds(arith.shli(b, idx, 2, int32))
                    items.append((idx, ok, pe))
                b.if_(leader, lambda: s.sts(results(bases)[0], BASE_S))
                # All remote reservations must finish before CTA zero exits.
                cluster_sync()
                start = s.lds(BASE_S)
                for idx, ok, pe in items:
                    s.store(ok, arith.addi(b, idx, start, int32), pe)

            def stage():
                # Reserve local slots in shared memory, then append each block to
                # the row's global lists: the sure ones straight into OUT (page table transform applied), the candidates as (key, value) pairs into CTA 0's shared memory

                def sure(k):
                    return arith.cmpi(b, ICmp.UGT, k, khm, int32)

                # find_bin has finished reading the histogram. Two counters let
                # both lists share one store instruction without a divergent branch.
                def put(k, off, state):
                    def insert():
                        pe = arith.addi(b, pos0, score_offset(off), int32)
                        higher = sure(k)
                        addr = s.sel(higher, CNT_S, CNT_T)
                        idx = llvm.atomicrmw(b, llvm.AtomicBinOp.ADD, s.sh(addr), b.i32(1),
                                             llvm.AtomicOrdering.MONOTONIC, int32, SHARED_PTR,
                                             syncscope=llvm.SyncScope.BLOCK)
                        start = s.sel(higher, 0, tie_off // 8)
                        at = arith.shli(b, arith.addi(b, start, idx, int32), 3, int32)
                        s.sts(vector.from_elements(b, [k, pe], int32x2), at, int32x2)
                    b.if_(arith.cmpi(b, ICmp.UGE, k, klo, int32), insert)
                    return []
                if full_tiles:
                    b.if_(whole, lambda: each(put, [], None), lambda: each(put, []))
                else:
                    each(put, [])
                nvvm.barrier(b)
                n_sure = s.lds(CNT_S)
                n_tie = s.lds(CNT_T)
                bases, leader = publish(n_sure, n_tie)
                # the page table loads are issued before the atomics' answer is needed
                def publish_rows(slots):
                    sel = []
                    for k in range(min(slots, K // NT)):
                        idx = arith.addi(b, thread_id, NT * k, int32)
                        ok = arith.cmpi(s.b, ICmp.ULT, idx, n_sure, int32)
                        idx_scaled = arith.shli(b, idx, 3, int32)
                        pos_base = arith.addi(b, idx_scaled, 4, int32)
                        idx_value = s.lds(pos_base)
                        pos = s.sel(ok, idx_value, 0)
                        sel.append((idx, ok, pos, s.pt_load(pos, ok)))
                    ties = []
                    for k in range(slots):
                        idx = arith.addi(b, thread_id, NT * k, int32)
                        ok = arith.cmpi(s.b, ICmp.ULT, idx, n_tie, int32)

                        def compute_tk():
                            idx_scaled = arith.shli(b, idx, 3, int32)
                            tk_base = arith.addi(b, idx_scaled, tie_off, int32)
                            idx_value = s.lds(tk_base, int32x2)
                            return words(b, idx_value, 2)

                        candidate = compute_tk()
                        tk = s.sel(ok, candidate[0], 0)
                        tp = s.sel(ok, candidate[1], 0)
                        ties.append((idx, ok, tk, tp, s.pt_load(tp, ok)))
                    base_s, base_t = broadcast(leader, results(bases))
                    for idx, ok, pos, pv in sel:
                        idx_index = arith.addi(b, idx, base_s, int32)
                        s.store(ok, idx_index, s.pt_fin(pv, pos, ok))
                    for idx, ok, tk, tp, pv in ties:
                        pv_offset = arith.muli(b, pv, 64, int32)
                        tp_masked = arith.andi(b, tp, 63, int32)
                        pair_base = arith.addi(b, pv_offset, tp_masked, int32)
                        ok_selected = s.sel(ok, pair_base, tp)
                        pair = vector.from_elements(b, [tk, ok_selected], int32x2)

                        def emit_st(pair=pair, idx=idx):
                            idx_index = arith.addi(b, idx, base_t, int32)
                            offset = arith.muli(b, idx_index, 8, int32)
                            local = s.sh(arith.addi(b, offset, REMOTE, int32))
                            dest = nvvm.mapa(b, local, b.i32(0))
                            b.st(pair, dest, int32x2, alignment=8, pointer_type=nvvm.SHARED_CLUSTER)

                        b.if_(ok, emit_st)

                if full_tiles:
                    small = s.all(arith.cmpi(b, ICmp.ULE, n_sure, NT, int32),
                                  arith.cmpi(b, ICmp.ULE, n_tie, NT, int32))
                    b.if_(small, lambda: publish_rows(1), lambda: publish_rows(TIE // NT))
                else:
                    publish_rows(TIE // NT)
        else:
            ln_index = arith.addi(b, ln, SPLIT - 1, int32)
            ln_high = arith.shrui(b, ln_index, SPLIT.bit_length() - 1, int32)
            ln_index_2 = arith.addi(b, ln_high, 3, int32)
            ch = arith.andi(b, ln_index_2, -4, int32)
            st = arith.muli(b, block_x, ch, int32)
            en_base = arith.addi(b, st, ch, int32)
            en = arith.minui(b, en_base, ln, int32)
            thread_id_scaled = arith.shli(b, thread_id, 2, int32)
            pos0 = arith.addi(b, thread_id_scaled, st, int32)

            def compute_raw(i):
                pos0_index = arith.addi(b, pos0, NT * 4 * i, int32)
                pos0_lt = arith.cmpi(s.b, ICmp.ULT, pos0_index, en, int32)
                pos0_index_2 = arith.addi(b, pos0, NT * 4 * i, int32)
                srow_at = s.at(s.srow, pos0_index_2, 4)
                return b.ld_if(pos0_lt, srow_at, count=4)

            raw = [compute_raw(i) for i in range(LVC)]
            # whole 128 B lines of the page table row only: the line of the last bytes would reach past the row
            thread_id_offset = arith.muli(b, thread_id, 128, int32)
            thread_id_index = arith.addi(b, thread_id_offset, 128, int32)

            def emit_prefetch():
                ptrow_at = s.at(s.ptrow, thread_id, 128)
                return nvvm.prefetch(b, ptrow_at, GLOBAL_PTR, level=nvvm.PrefetchCacheLevel.L2)

            b.if_(arith.cmpi(s.b, ICmp.ULE, thread_id_index, ((cfg["W"] + 63) // 64) * 4, int32), emit_prefetch)
            s.zero_scratch()
            nvvm.barrier(b)
            st_cmp = arith.cmpi(s.b, ICmp.UGE, st, en, int32)
            en_minus_st = arith.subi(b, en, st, int32)
            st_selected = s.sel(st_cmp, 0, en_minus_st)
            nv_base = arith.addi(b, st_selected, 4095, int32)
            nv = arith.shrui(b, nv_base, 12, int32)      # the vectors of the chunk
            live = lambda i: arith.cmpi(s.b, ICmp.ULT, i, nv, int32)
            ln_cmp = arith.cmpi(s.b, ICmp.UGT, ln, NL, int32)
            ln_minus_nl = arith.subi(b, ln, NL, int32)
            lo = s.sel(ln_cmp, ln_minus_nl, 0)

            def convert(i, keys):             # 1: the keys, the chunk's histogram of key >> 20
                keys = list(keys)
                for jj in range(4):
                    pe = arith.addi(b, pos0, NT * 4 * i + jj, int32)
                    k = raw[i][jj]
                    if NI or NL:
                        pe_lt = arith.cmpi(s.b, ICmp.ULT, pe, NI, int32)
                        pe_cmp = arith.cmpi(s.b, ICmp.UGE, pe, lo, int32)
                        pe_any = s.any(pe_lt, pe_cmp)
                        k = s.sel(pe_any, 0x7F800000, k)
                    pe_cmp = arith.cmpi(s.b, ICmp.UGE, pe, en, int32)
                    k = s.sel(pe_cmp, 0, s.order_key(k))
                    k_cmp = arith.cmpi(s.b, ICmp.NE, k, 0, int32)
                    k_high = arith.shrui(b, k, 20, int32)
                    k_scaled = arith.shli(b, k_high, 2, int32)
                    s.red(k_cmp, k_scaled)
                    keys[4 * i + jj] = k
                return keys
            keys = s.over(LVC, live, convert, [x for v in raw for x in v])
            each = lambda step, state, live=live: s.each(keys, LVC, live, step, state)
            nvvm.barrier(b)
            # 2: the chunk histograms summed in the row's global one (summing through distributed shared memory instead was measured: 0.7 us slower, the remote
            # traffic is the cost); every CTA finds the threshold bin of the sum (all get the same answer)
            merge(HIST_OFF, 0)
            bin1, need1 = s.find_bin(HIST_OFF, K, NBIN)
            bin1_scaled = arith.shli(b, bin1, 2, int32)
            n1 = s.lds(bin1_scaled)
            cs = arith.subi(b, K, need1, int32)
            klo = arith.shli(b, bin1, 20, int32)
            khm = arith.ori(b, klo, 0xFFFFF, int32)
            n1_cmp = arith.cmpi(s.b, ICmp.UGT, n1, TIE, int32)
            bin1_cmp = arith.cmpi(s.b, ICmp.EQ, bin1, 0, int32)
            slow = s.any(n1_cmp, bin1_cmp)      # more candidates than fit, or bin 0 (where the invalid key 0 lives)
            tb = b.gep(gb, G_TIE * 4)

            def stage():
                # 3: each CTA stages its sure positions (key above the bin) and candidates (inside it) in shared memory (one block scan for the offsets), then appends them to
                # the row's global lists: the sure ones straight into OUT (page table transform applied), the candidates as (key, value) pairs into the scratch

                def sure(k):
                    k_high = arith.shrui(b, k, 20, int32)
                    return arith.cmpi(s.b, ICmp.UGT, k_high, bin1, int32)

                def inside(k):
                    k_high = arith.shrui(b, k, 20, int32)
                    return arith.cmpi(s.b, ICmp.EQ, k_high, bin1, int32)

                def compute_packed(k, off, st):
                    k_inside = inside(k)
                    k_sure = sure(k)
                    k_inc = s.inc(k_sure, st[0])
                    return [s.inc(k_inside, k_inc, 65536)]

                packed, = each(compute_packed, [0])
                ex = s.warp_offset(packed, 2)

                def put(k, off, st):
                    at_sure, at_tie = st
                    pe = arith.addi(b, pos0, off, int32)
                    b.if_(sure(k), lambda: s.sts(pe, at_sure))

                    def emit_sts():
                        value_vec = vector.from_elements(b, [k, pe], int32x2)
                        return s.sts(value_vec, at_tie, int32x2)

                    b.if_(inside(k), emit_sts)
                    k_sure = sure(k)
                    return [s.inc(k_sure, at_sure, 4), s.inc(inside(k), at_tie, 8)]
                ex_masked = arith.andi(b, ex, 65535, int32)
                ex_scaled = arith.shli(b, ex_masked, 2, int32)
                ex_scaled_index = arith.addi(b, ex_scaled, SEL_OFF, int32)
                ex_high = arith.shrui(b, ex, 16, int32)
                ex_scaled_2 = arith.shli(b, ex_high, 3, int32)
                each(put, [ex_scaled_index, arith.addi(b, ex_scaled_2, TIE_OFF, int32)])
                nvvm.barrier(b)
                counts = s.lds(CNT_S)
                n_sure = arith.andi(b, counts, 65535, int32)
                n_tie = arith.shrui(b, counts, 16, int32)
                bases, leader = publish(n_sure, n_tie)
                # the page table loads are issued before the atomics' answer is needed
                def publish_rows(slots):
                    sel = []
                    for k in range(min(slots, K // NT)):
                        idx = arith.addi(b, thread_id, NT * k, int32)
                        ok = arith.cmpi(s.b, ICmp.ULT, idx, n_sure, int32)
                        idx_scaled = arith.shli(b, idx, 2, int32)
                        pos_base = arith.addi(b, idx_scaled, SEL_OFF, int32)
                        idx_value = s.lds(pos_base)
                        pos = s.sel(ok, idx_value, 0)
                        sel.append((idx, ok, pos, s.pt_load(pos, ok)))
                    ties = []
                    for k in range(slots):
                        idx = arith.addi(b, thread_id, NT * k, int32)
                        ok = arith.cmpi(s.b, ICmp.ULT, idx, n_tie, int32)

                        def compute_tk():
                            idx_scaled = arith.shli(b, idx, 3, int32)
                            tk_base = arith.addi(b, idx_scaled, TIE_OFF, int32)
                            idx_value = s.lds(tk_base, int32x2)
                            return words(b, idx_value, 2)

                        candidate = compute_tk()
                        tk = s.sel(ok, candidate[0], 0)
                        tp = s.sel(ok, candidate[1], 0)
                        ties.append((idx, ok, tk, tp, s.pt_load(tp, ok)))
                    base_s, base_t = broadcast(leader, results(bases))
                    for idx, ok, pos, pv in sel:
                        idx_index = arith.addi(b, idx, base_s, int32)
                        s.store(ok, idx_index, s.pt_fin(pv, pos, ok))
                    for idx, ok, tk, tp, pv in ties:
                        pv_offset = arith.muli(b, pv, 64, int32)
                        tp_masked = arith.andi(b, tp, 63, int32)
                        pair_base = arith.addi(b, pv_offset, tp_masked, int32)
                        ok_selected = s.sel(ok, pair_base, tp)
                        pair = vector.from_elements(b, [tk, ok_selected], int32x2)

                        def emit_st(pair=pair, idx=idx):
                            idx_index = arith.addi(b, idx, base_t, int32)
                            tb_at = s.at(tb, idx_index, 8)
                            return b.st(pair, tb_at, int32x2, alignment=8)

                        b.if_(ok, emit_st)

                if cfg.get("COMPACT_RANK", False):
                    # Both counts are CTA-wide. All threads take the same barrier.
                    small = s.all(arith.cmpi(b, ICmp.ULE, n_tie, NT, int32),
                                  arith.cmpi(b, ICmp.ULE, n_sure, NT, int32))
                    b.if_(small, lambda: publish_rows(1), lambda: publish_rows(TIE // NT))
                else:
                    publish_rows(TIE // NT)

        def collect():
            b.if_(arith.xori(b, slow, b.const(1, int1), int1), stage)
            cluster_sync()

        if full_tiles:
            # Uniform across the cluster. Saturated and partial rows always
            # use the general path, as do bins needing any tie selection.
            complete_bin = arith.cmpi(b, ICmp.EQ, n1, need1, int32)
            direct_ok = s.all(complete_bin, whole, exact)
            b.if_(direct_ok, direct_warps if peer_hist else direct, collect)
        else:
            collect()
        # every CTA has read the histogram and added to the counters: each hands a slice of the row's global histogram back zeroed
        HS = NBIN // SPLIT
        rank_offset = arith.muli(b, block_x, HS, int32)
        slice_ = arith.addi(b, rank_offset, thread_id, int32)

        def emit_st():
            zero_const = b.i32(0)
            slice_gword = gword(slice_)
            if distributed:
                b.if_(arith.xori(b, exact, b.const(1, int1), int1), lambda: b.st(zero_const, gword(slice_, G_COARSE), int32))
            return b.st(zero_const, slice_gword, int32)

        if peer_hist:
            # Four blocks clear exactly NBIN words after a full recount.
            b.if_(arith.xori(b, exact, b.const(1, int1), int1),
                  lambda: b.st(b.i32(0), gword(slice_, G_COARSE), int32))
        else:
            b.if_(arith.cmpi(s.b, ICmp.ULT, thread_id, HS, int32), emit_st)
        if not distributed:
            thread_id_lt = arith.cmpi(s.b, ICmp.ULT, thread_id, 2, int32)

            def emit_st():
                zero_const = b.i32(0)
                thread_id_gword = gword(thread_id, G_NS)
                return b.st(zero_const, thread_id_gword, int32)

            b.if_(s.all(first, thread_id_lt), emit_st)

        def rank_ties(slots):
            # 4 (first CTA): the candidates (slots per thread, from CTA 0) are ranked by two 10 bit radix rounds
            cand = []
            for k in range(slots):
                idx = arith.addi(b, thread_id, NT * k, int32)
                ok = arith.cmpi(s.b, ICmp.ULT, idx, n1, int32)
                if distributed:
                    offset = arith.muli(b, idx, 8, int32)
                    pair = s.lds(arith.addi(b, offset, REMOTE, int32), int32x2)
                    ck, cp = words(b, pair, 2)
                else:
                    tb_at = s.at(tb, idx, 8)
                    ck, cp = b.ld_if(ok, tb_at, count=2, cache=nvvm.LoadCacheModifierKind.CG)
                ck_high = arith.shrui(b, ck, 10, int32)
                r2 = arith.andi(b, ck_high, 1023, int32)
                r2_scaled = arith.shli(b, r2, 2, int32)
                r2_off_index = arith.addi(b, r2_scaled, R2_OFF, int32)
                s.red(ok, r2_off_index)
                cand.append((ok, ck, r2, lambda keep, cp=cp: s.sel(keep, cp, -1)))
            s.rank(cand, need1, klo, cs)

        def refine_all():
            # slow path, on every CTA of the cluster: two refine rounds narrow the key (bits 19..8, then 11..0), each a histogram of the chunk's keys in the current
            # range summed over the cluster; then the keys above the final key go to the first slots, the first `need` equal ones (any order) behind them, the
            # offsets of the CTAs from two atomics. Key 0 (invalid, padding) is never counted.
            for i in range(NBIN // NT):        # two 4096-bin histograms over the TIE staging area, which the slow path does not use
                thread_id_index = arith.addi(b, thread_id, NT * i, int32)
                thread_id_scaled = arith.shli(b, thread_id_index, 2, int32)
                at = arith.addi(b, thread_id_scaled, tie_off, int32)
                s.sts(0, at)
                at_index = arith.addi(b, at, NBIN * 4, int32)
                s.sts(0, at_index)
            nvvm.barrier(b)

            def refine(lo_key, hi_key, shift, need, off, word):
                def hist(k, o, st):
                    k_cmp = arith.cmpi(s.b, ICmp.NE, k, 0, int32)
                    k_cmp_2 = arith.cmpi(s.b, ICmp.UGE, k, lo_key, int32)
                    k_cmp_3 = arith.cmpi(s.b, ICmp.ULE, k, hi_key, int32)
                    k_all = s.all(k_cmp, k_cmp_2, k_cmp_3)
                    k_high = arith.shrui(b, k, shift, int32)
                    k_masked = arith.andi(b, k_high, 4095, int32)
                    k_scaled = arith.shli(b, k_masked, 2, int32)
                    off_index = arith.addi(b, k_scaled, off, int32)
                    s.red(k_all, off_index)
                    return st
                each(hist, [])
                nvvm.barrier(b)
                merge(off, word)
                return s.find_bin(off, need, NBIN)
            b2, need2 = refine(klo, khm, 8, need1, tie_off, h2)
            b2_shifted = arith.shli(b, b2, 8, int32)
            lo2 = arith.ori(b, b2_shifted, klo, int32)
            b3, need3 = refine(lo2, arith.ori(b, lo2, 0xFF, int32), 0, need2, tie_off + NBIN * 4, h3)
            b3_masked = arith.andi(b, b3, 255, int32)
            tk = arith.ori(b, b3_masked, lo2, int32)
            # the equal count can reach the row length (17 bits), so it is not packed with the greater one: two block scans (scan counters 0 and 1)

            def gt(k):
                k_cmp = arith.cmpi(s.b, ICmp.NE, k, 0, int32)
                k_cmp_2 = arith.cmpi(s.b, ICmp.UGT, k, tk, int32)
                return s.all(k_cmp, k_cmp_2)

            def eq(k):
                k_cmp = arith.cmpi(s.b, ICmp.NE, k, 0, int32)
                k_cmp_2 = arith.cmpi(s.b, ICmp.EQ, k, tk, int32)
                return s.all(k_cmp, k_cmp_2)

            n_gt, n_eq = each(lambda k, off, st: [s.inc(gt(k), st[0]), s.inc(eq(k), st[1])], [0, 0], live=live if distributed else None)
            g_off = s.warp_offset(n_gt, 0)
            e_off = s.warp_offset(n_eq, 1)
            nvvm.barrier(b)
            bases, leader = publish(s.lds(SCR_OFF + 288), s.lds(SCR_OFF + 292), packed=False)
            base_g, base_e = broadcast(leader, results(bases))
            g_off = arith.addi(b, g_off, base_g, int32)
            e_off = arith.addi(b, e_off, base_e, int32)

            def put(k, off, st):
                lg, le = st
                rk = arith.addi(b, e_off, le, int32)
                k_gt = gt(k)
                rk_lt = arith.cmpi(s.b, ICmp.ULT, rk, need3, int32)
                rk_all = s.all(rk_lt, eq(k))
                keep = s.any(k_gt, rk_all)
                k_gt = gt(k)
                slot_base = arith.addi(b, g_off, lg, int32)
                k_minus_need3 = arith.subi(b, K, need3, int32)
                slot_base_2 = arith.addi(b, k_minus_need3, rk, int32)
                slot = s.sel(k_gt, slot_base, slot_base_2)
                pos0_index = arith.addi(b, pos0, score_offset(off) if distributed else off, int32)
                pos0_transform = s.transform(pos0_index, keep)
                s.store(keep, slot, pos0_transform)
                return [s.inc(gt(k), lg), s.inc(eq(k), le)]
            each(put, [0, 0], live=live if distributed else None)
            # the cluster is done with the refine histograms and the counters: each CTA hands a slice of both back zeroed
            cluster_sync()

            def zero_slice():
                zero_const = b.i32(0)
                slice_gword = gword(slice_, h2)
                b.st(zero_const, slice_gword, int32)
                zero_const = b.i32(0)
                slice_gword = gword(slice_, h3)
                b.st(zero_const, slice_gword, int32)
            b.if_(arith.cmpi(s.b, ICmp.ULT, thread_id, HS, int32), zero_slice)

            if not distributed:
                thread_id_lt = arith.cmpi(s.b, ICmp.ULT, thread_id, 2, int32)

                def emit_st():
                    zero_const = b.i32(0)
                    thread_id_gword = gword(thread_id, G_NS)
                    return b.st(zero_const, thread_id_gword, int32)

                b.if_(s.all(first, thread_id_lt), emit_st)

        def warp_rank():
            s.warp_rank(REMOTE, n1, need1, cs, 1, paged=True)

        def finish():
            def rank_medium():
                s.warp_rank(REMOTE, n1, need1, cs, 3, paged=True)
            b.if_(arith.cmpi(b, ICmp.ULE, n1, 96, int32), rank_medium, many)

        def many():
            # n1 is the merged bin count. One candidate per lane suffices
            # for small bins. Preserve all four slots for larger bins.
            if cfg.get("COMPACT_RANK", False):
                small = arith.cmpi(b, ICmp.ULE, n1, NT, int32)
                b.if_(small, lambda: rank_ties(1), lambda: rank_ties(TIE // NT))
            else:
                rank_ties(TIE // NT)

        if distributed:
            rank_owner = s.all(first, arith.xori(b, direct_ok, b.const(1, int1), int1)) if full_tiles else first
            b.if_(slow, refine_all, lambda: b.if_(rank_owner, lambda: b.if_(arith.cmpi(b, ICmp.ULE, n1, 32, int32), warp_rank, finish)))
        else:
            b.if_(slow, refine_all, lambda: b.if_(first, many))

    # rows of at most V2MAX columns (the short ones included): the register kernel of gen_topk_kernel on the first CTA of the cluster, the others leave; no
    # cluster barrier is used for such a row
    def select_narrow():
        width = min(cfg["W"], MAXV, V2MAX)
        paths = [(limit, fine) for limit, fine in cfg.get("PATHS", ()) if limit < width]

        def dispatch(i):
            if i == len(paths):
                select_row(s, dict(cfg, W=width))
                return
            limit, fine = paths[i]
            b.if_(arith.cmpi(b, ICmp.ULE, ln, limit, int32),
                  lambda: select_row(s, dict(cfg, W=limit, FINE=fine)), lambda: dispatch(i + 1))

        dispatch(0)

    narrow = lambda: b.if_(first, select_narrow)
    b.if_(arith.cmpi(s.b, ICmp.ULE, ln, V2MAX, int32), narrow, wide)
    return name, b.func(name, max_threads=NT, cluster=(SPLIT, 1, 1))
