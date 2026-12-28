from aic.core.codegen.dtypes import GLOBAL_PTR, SHARED_PTR, int1, int32, int32x2, int32x4, int64, llvm_struct
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.nvgpu.common.memory import load_aligned_shared, store_aligned_shared
from aic.core.codegen.packing import words
from aic.core.dialects import arith, llvm, nvvm, vector
from aic.core.dialects.arith import ICmp

from .topk_lowering import K, NBIN, NT, R2_OFF, SCR_OFF, SEL_OFF as SL_OFF, SMEM_SEL as SMEM, TIE_OFF as CAND_OFF

PS = 64
HIST_OFF = 0
CAP = 1024
MAXW = 40960


def results(value):
    """the results of b.if_ as a list"""
    return [value] if isinstance(value, str) else list(value or [])


class Select:
    """What the register top-k is built from (gen_topk_kernel and the cluster kernel of paged_cluster): the pointers and the length of row `row`, the
    shared memory scratch (smem, shared pointer), the block scans, the page table transform. Integer operands of the helpers may be Python ints (i32
    constants)."""

    def __init__(self, b, smem, scores, lens, pt, out, row, SS, PTS, *, optimized=False):
        self.b = b
        self.smem = smem
        self.thread_x = b.read_thread_x()
        self.lane = arith.andi(self.b, self.thread_x, 31, int32)
        self.warp = arith.shrui(self.b, self.thread_x, 5, int32)
        lens_at = self.at(lens, row, 4)
        self.optimized = optimized
        if optimized:
            self.zero_scratch()
            nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)
            nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)
        self.ln = b.ld(lens_at, int32)
        self.ptrow = self.at(pt, row, PTS * 4)
        self.outrow = self.at(out, row, K * 4)
        self.srow = self.at(scores, row, SS * 4)

    # --- i32 values
    def c(self, x):
        return self.b.i32(x) if isinstance(x, int) else x

    def sel(self, cond, x, y):
        return arith.select(self.b, cond, self.c(x), self.c(y), int32)

    def inc(self, cond, x, n=1):
        """x + n where cond holds"""
        return self.sel(cond, arith.addi(self.b, self.c(x), self.c(n), int32), x)

    def all(self, *conds):
        return arith.all_of(self.b, conds)

    def any(self, x, y):
        return arith.ori(self.b, x, y, int1)

    def at(self, base, index, n):
        """base + index * n bytes (index: u32)"""
        b = self.b
        index_i64 = arith.cast(b, self.c(index), int64)
        n_offset = arith.muli(b, index_i64, n, int64)
        return b.gep(base, n_offset)

    def order_key(self, k):
        """the order preserving u32 key of the f32 bits k: bits ^ (sign ? 0xFFFFFFFF : 0x80000000)"""
        k_high = arith.shrsi(self.b, k, 31, int32)
        k_bits = arith.ori(self.b, k_high, -2 ** 31, int32)
        return arith.xori(self.b, k, k_bits, int32)

    # --- shared memory, at byte offsets from smem
    def sh(self, offset):
        return self.b.gep(self.smem, self.c(offset), int32, pointer_type=SHARED_PTR)

    def lds(self, offset, ty=int32):
        offset_ptr = self.sh(offset)
        return load_aligned_shared(self.b, offset_ptr, ty)

    def sts(self, value, offset, ty=int32):
        store_aligned_shared(self.b, self.c(value), self.sh(offset), ty)

    def red(self, cond, offset, value=1):
        """the shared u32 at offset += value where cond holds (the returned value unused: red.shared)"""
        def add():
            offset_ptr = self.sh(offset)
            llvm.atomicrmw(self.b, llvm.AtomicBinOp.ADD, offset_ptr, self.c(value), llvm.AtomicOrdering.MONOTONIC, int32, SHARED_PTR,
                           syncscope=llvm.SyncScope.BLOCK)
        self.b.if_(cond, add)

    def zero_scratch(self):
        """the 4096-bin histogram, the two radix histograms and the scan counters to zero (before a barrier)"""
        s = self
        t4 = arith.shli(self.b, self.thread_x, 2, int32)
        value_const = s.b.dense(0, int32x4)
        thread_id_scaled = arith.shli(s.b, s.thread_x, 4, int32)
        s.sts(value_const, thread_id_scaled, int32x4)
        t4_index = arith.addi(s.b, t4, R2_OFF, int32)
        s.sts(0, t4_index)
        t4_index = arith.addi(s.b, t4, R2_OFF + 4096, int32)
        s.sts(0, t4_index)

        def emit_sts():
            t4_index = arith.addi(s.b, t4, SCR_OFF + 288, int32)
            return s.sts(0, t4_index)

        s.b.if_(arith.cmpi(s.b, ICmp.ULT, s.thread_x, 8, int32), emit_sts)

    # --- the row's page table and output
    def pt_load(self, pos, cond):
        """the page table entry of position pos (issued early, used by pt_fin)"""
        pos_high = arith.shrui(self.b, pos, 6, int32)
        ptrow_at = self.at(self.ptrow, pos_high, 4)
        return self.b.ld_if(cond, ptrow_at)

    def pt_fin(self, pv, pos, cond):
        """page_table[pos >> 6] * 64 + (pos & 63) where cond holds, else -1"""
        pv_offset = arith.muli(self.b, pv, 64, int32)
        pos_masked = arith.andi(self.b, pos, 63, int32)
        pv_index = arith.addi(self.b, pv_offset, pos_masked, int32)
        return self.sel(cond, pv_index, -1)

    def transform(self, pos, cond):
        return self.pt_fin(self.pt_load(pos, cond), pos, cond)

    def store(self, cond, slot, value):
        """out[row, slot] = value where cond holds"""
        self.b.st_if(cond, value, self.at(self.outrow, slot, 4), int32)

    # --- scans
    def warp_scan(self, v):
        """the inclusive sum of v over the lanes of the warp (shfl.up)"""
        b = self.b
        inc = v
        pair = llvm_struct(int32, int1)
        for d in (1, 2, 4, 8, 16):
            r = nvvm.shfl_sync(b, nvvm.ShflKind.UP, b.i32(-1), inc, b.i32(d), b.i32(0), int32, return_value_and_is_valid=True)
            inc = self.inc(llvm.extractvalue(b, r, [1], pair), inc, llvm.extractvalue(b, r, [0], pair))
        return inc

    def warp_offset(self, v, slot):
        """the exclusive offset of the packed count v over the block: a warp scan plus one shared memory atomic per warp on scan counter `slot` (the
        warps in whichever order they arrive; nothing downstream depends on it). No barrier."""
        b = self.b
        def take(inc):
            value_ptr = self.sh(SCR_OFF + 288 + 4 * slot)
            return [llvm.atomicrmw(b, llvm.AtomicBinOp.ADD, value_ptr, inc, llvm.AtomicOrdering.MONOTONIC, int32, SHARED_PTR,
                                   syncscope=llvm.SyncScope.BLOCK)]
        return self.reserve_warp(v, take)

    def reserve_warp(self, v, reserve):
        """Reserve the warp total from lane 31 and return each lane's exclusive start."""
        b = self.b
        inc = self.warp_scan(v)
        old = b.if_(arith.cmpi(self.b, ICmp.EQ, self.lane, 31, int32), lambda: reserve(inc), lambda: [b.i32(0)], result_types=[int32])
        old = nvvm.shfl_sync(b, nvvm.ShflKind.IDX, b.i32(-1), old, b.i32(31), b.i32(31), int32)
        inc_minus_v = arith.subi(self.b, inc, v, int32)
        return arith.addi(self.b, inc_minus_v, old, int32)

    def find_bin(self, hoff, need, nb, counts=None):
        """the bin of the histogram at byte offset hoff (nb bins) with count(> bin) < need <= count(>= bin): (bin, need - count(> bin)). Two barriers:
        after the warp sums are stored and after the owner of the bin has published it (the prefix of the lower warps is a shuffle reduction of the warp
        sums, like the library's find_threshold)."""
        b = self.b
        thread_id = self.thread_x
        lane = self.lane
        warp = self.warp
        ppt = nb // NT
        assert ppt in (1, 4)
        if counts is not None:
            cs = counts
        elif ppt == 4:                       # the counts of this thread's 4 bins, highest bin first
            thread_id_scaled = arith.shli(b, thread_id, 4, int32)
            thread_id_delta = arith.subi(b, (nb - 4) * 4 + hoff, thread_id_scaled, int32)
            thread_id_value = self.lds(thread_id_delta, int32x4)
            cs = words(b, thread_id_value)[::-1]
        else:
            thread_id_scaled = arith.shli(b, thread_id, 2, int32)
            thread_id_delta = arith.subi(b, (nb - 1) * 4 + hoff, thread_id_scaled, int32)
            cs = [self.lds(thread_id_delta)]
        total = cs[0]
        for x in cs[1:]:
            total = arith.addi(b, total, x, int32)
        warp_total = nvvm.redux_sync(b, nvvm.ReductionKind.ADD, total, b.i32(-1), int32)

        def emit_sts():
            warp_scaled = arith.shli(b, warp, 2, int32)
            scr_off_index = arith.addi(b, warp_scaled, SCR_OFF, int32)
            return self.sts(warp_total, scr_off_index)

        b.if_(arith.cmpi(self.b, ICmp.EQ, lane, 31, int32), emit_sts)
        nvvm.barrier(b)
        lane_lt = arith.cmpi(self.b, ICmp.ULT, lane, warp, int32)
        lane_scaled = arith.shli(b, lane, 2, int32)
        ws_base = arith.addi(b, lane_scaled, SCR_OFF, int32)
        lane_value = self.lds(ws_base)
        ws = self.sel(lane_lt, lane_value, 0)
        ws = nvvm.redux_sync(b, nvvm.ReductionKind.ADD, ws, b.i32(-1), int32)
        inc = self.warp_scan(total)
        inc_minus_total = arith.subi(b, inc, total, int32)
        prev = arith.addi(b, inc_minus_total, ws, int32)
        prev_lt = arith.cmpi(self.b, ICmp.ULT, prev, need, int32)
        here_base = arith.addi(b, inc, ws, int32)
        inc_cmp = arith.cmpi(self.b, ICmp.UGE, here_base, need, int32)
        here = self.all(prev_lt, inc_cmp)
        if self.optimized:
            def publish():
                # Only the winning thread descends into its four counts.
                remain = arith.subi(b, need, prev, int32)
                if ppt == 4:
                    high = arith.addi(b, cs[0], cs[1], int32)
                    lower = arith.cmpi(b, ICmp.UGT, remain, high, int32)
                    remain = self.sel(lower, arith.subi(b, remain, high, int32), remain)
                    a0 = self.sel(lower, cs[2], cs[0])
                    second = arith.cmpi(b, ICmp.UGT, remain, a0, int32)
                    remain = self.sel(second, arith.subi(b, remain, a0, int32), remain)
                    digit = arith.shli(b, thread_id, 2, int32)
                    digit = self.inc(second, self.inc(lower, digit, 2))
                else:
                    digit = thread_id
                self.sts(arith.subi(b, nb - 1, digit, int32), SCR_OFF + 256)
                self.sts(remain, SCR_OFF + 260)
                if counts is not None:
                    self.sts(cs[0] if ppt == 1 else self.sel(second, self.sel(lower, cs[3], cs[1]), a0), SCR_OFF + 264)

            b.if_(here, publish)
        else:
            for k, count in enumerate(cs):
                acc = arith.addi(b, prev, count, int32)
                acc_cmp = arith.cmpi(self.b, ICmp.UGE, acc, need, int32)
                found = self.all(acc_cmp, here)
                if ppt == 4:
                    bn_choice = arith.shli(b, thread_id, 2, int32)
                else:
                    bn_choice = thread_id
                bn = arith.subi(b, nb - 1 - k, bn_choice, int32)
                nn = arith.subi(b, need, prev, int32)

                def publish(bn=bn, nn=nn):
                    self.sts(bn, SCR_OFF + 256)
                    self.sts(nn, SCR_OFF + 260)
                b.if_(found, publish)
                found_xor = arith.xori(b, found, b.const(1, int1), int1)
                here = self.all(here, found_xor)
                prev = acc
        nvvm.barrier(b)
        pair = self.lds(SCR_OFF + 256), self.lds(SCR_OFF + 260)
        return (*pair, self.lds(SCR_OFF + 264)) if counts is not None else pair

    def warp_rank(self, base, count, needed, start, groups, *, paged=False):
        """Warp w ranks positions w + 32j. Break ties by staging order."""
        b = self.b
        peers = []
        for j in range(groups):
            index = arith.addi(b, self.lane, 32 * j, int32)
            valid = arith.cmpi(b, ICmp.ULT, index, count, int32)
            offset = arith.shli(b, self.sel(valid, index, 0), 3, int32)
            pair = self.lds(arith.addi(b, offset, base, int32), int32x2)
            key, pos = words(b, pair, 2)
            peers.append((index, valid, key, pos))
        owner = arith.cmpi(b, ICmp.EQ, self.lane, self.warp, int32)
        for j, (_, valid, key, pos) in enumerate(peers):
            candidate = nvvm.shfl_sync(b, nvvm.ShflKind.IDX, b.i32(-1), key, self.warp, b.i32(31), int32)
            target = arith.addi(b, self.warp, 32 * j, int32)
            votes = b.i32(0)
            for index, live, peer, _ in peers:
                before = arith.cmpi(b, ICmp.ULT, index, target, int32)
                greater = arith.cmpi(b, ICmp.UGT, peer, candidate, int32)
                same = arith.cmpi(b, ICmp.EQ, peer, candidate, int32)
                precedes = self.all(live, self.any(greater, self.all(same, before)))
                votes = self.inc(precedes, votes)
            rank = nvvm.redux_sync(b, nvvm.ReductionKind.ADD, votes, b.i32(-1), int32)
            keep = self.all(valid, owner, arith.cmpi(b, ICmp.ULT, rank, needed, int32))
            self.store(keep, arith.addi(b, start, rank, int32), pos if paged else self.transform(pos, keep))

    def rank(self, cand, need1, klo, cs):
        """The exact rank of the candidates (the keys inside the threshold bin): the second 10-bit radix round over them (the first one's histogram,
        bits 19..10, is in shared memory), the keys above the threshold key and the first `need` equal to it are written to the slots after the cs sure
        ones. cand: (valid, key, its bits 19..10, value(kept) -> the output value) of each candidate slot of this thread."""
        b = self.b
        nvvm.barrier(b)
        b2, need2 = self.find_bin(R2_OFF, need1, 1024)
        for ok, ck, r2, _ in cand:
            r2_cmp = arith.cmpi(self.b, ICmp.EQ, r2, b2, int32)
            r2_cmp_all = self.all(r2_cmp, ok)
            ck_masked = arith.andi(b, ck, 1023, int32)
            ck_scaled = arith.shli(b, ck_masked, 2, int32)
            self.red(r2_cmp_all, arith.addi(b, ck_scaled, R2_OFF + 4096, int32))
        nvvm.barrier(b)
        b3, need3 = self.find_bin(R2_OFF + 4096, need2, 1024)
        b2_shifted = arith.shli(b, b2, 10, int32)
        klo_bits = arith.ori(b, b2_shifted, klo, int32)
        tk = arith.ori(b, klo_bits, b3, int32)

        def compute_rel(ok, ck):
            ck_cmp = arith.cmpi(self.b, ICmp.UGT, ck, tk, int32)
            ck_cmp_all = self.all(ck_cmp, ok)
            ck_cmp_2 = arith.cmpi(self.b, ICmp.EQ, ck, tk, int32)
            return (ck_cmp_all, self.all(ck_cmp_2, ok))

        rel = [compute_rel(ok, ck) for ok, ck, _, _ in cand]
        packed = self.c(0)
        for gt, eq in rel:
            packed = self.inc(eq, self.inc(gt, packed), 65536)
        ex = self.warp_offset(packed, 1)
        eqs = arith.shrui(b, ex, 16, int32)
        eqs_clamped = arith.minui(b, eqs, need3, int32)
        ex_masked = arith.andi(b, ex, 65535, int32)
        slot_base = arith.addi(b, eqs_clamped, ex_masked, int32)
        slot = arith.addi(b, slot_base, cs, int32)
        for (gt, eq), (_, _, _, value) in zip(rel, cand):
            eqs_lt = arith.cmpi(self.b, ICmp.ULT, eqs, need3, int32)
            keep = self.any(gt, self.all(eqs_lt, eq))
            eqs = self.inc(eq, eqs)
            self.store(keep, slot, value(keep))
            slot = self.inc(keep, slot)

    # --- the keys in registers: vectors of 4
    def over(self, count, live, step, state):
        """state = step(i, state) for the vectors i = 0 .. count - 1; vector i > 0 only while live(i) holds (a block uniform test: the vectors from the
        first one not live on are skipped, so the work follows the row length and not the width of the buffer)"""
        b = self.b
        state = list(step(0, list(state)))

        def rest(i, st):
            if i >= count:
                return st
            r = b.if_(live(i), lambda: rest(i + 1, list(step(i, st))), (lambda: st) if st else None, result_types=[int32] * len(st))
            return results(r)
        return rest(1, state)

    def each(self, keys, count, live, step, state):
        """state = step(key, offset of its position in the vector block, state) for the keys of the live vectors (over); live None: all of them.
        Each pass sees fresh (opaque) keys, so its conditions are recomputed rather than shared with the pass before."""
        def vec(i, st):
            for jj in range(4):
                st = step(self.b.opaque(keys[4 * i + jj]), NT * 4 * i + jj, st)
            return st
        if live is None:
            state = list(state)
            for i in range(count):
                state = vec(i, state)
            return state
        return self.over(count, live, vec, state)


def select_row(s, cfg):
    """the top-k of the row of the Select s into its output row (cfg: SS, PTS, NI, NL, W)"""
    b = s.b
    thread_id = s.thread_x
    ln = s.ln
    NI = cfg["NI"]
    NL = cfg["NL"]
    W = cfg["W"]
    LV = -(-W // (4 * NT))
    assert cfg["SS"] % 4 == 0 and W <= MAXW and LV >= 1
    t4 = arith.shli(b, thread_id, 2, int32)

    def load(i, bound):
        t4_index = arith.addi(b, t4, NT * 4 * i, int32)
        t4_lt = arith.cmpi(s.b, ICmp.ULT, t4_index, bound, int32)
        t4_index_2 = arith.addi(b, t4, NT * 4 * i, int32)
        srow_at = s.at(s.srow, t4_index_2, 4)
        return b.ld_if(t4_lt, srow_at, count=4)

    # the first vectors of the row are requested before the row length is known to be long (positions past the length read other columns of the
    # same buffer: harmless, masked later); their guard must stay a real predicate, else ptxas sinks the loads behind the length branch
    PRE = min(LV, 2)
    t4o = b.opaque(t4)

    def compute_raw(i):
        t4o_index = arith.addi(b, t4o, NT * 4 * i, int32)
        t4o_lt = arith.cmpi(s.b, ICmp.ULT, t4o_index, W, int32)
        t4_index = arith.addi(b, t4, NT * 4 * i, int32)
        srow_at = s.at(s.srow, t4_index, 4)
        return b.ld_if(t4o_lt, srow_at, count=4)

    raw = [compute_raw(i) for i in range(PRE)]

    def short():                          # rows of at most K tokens: ascending positions, -1 padded
        for k in range(K // NT):
            j = arith.addi(b, thread_id, NT * k, int32)
            j_lt = arith.cmpi(s.b, ICmp.ULT, j, ln, int32)
            j_transform = s.transform(j, j_lt)
            outrow_at = s.at(s.outrow, j, 4)
            b.st(j_transform, outrow_at, int32)

    def long():                           # prefetch the page table row, zero the scratch, issue the loads of the other vectors
        thread_id_offset = arith.muli(b, thread_id, 128, int32)

        def emit_prefetch():
            ptrow_at = s.at(s.ptrow, thread_id, 128)
            return nvvm.prefetch(b, ptrow_at, GLOBAL_PTR, level=nvvm.PrefetchCacheLevel.L2)

        b.if_(arith.cmpi(s.b, ICmp.ULT, thread_id_offset, ((W + 63) // 64) * 4, int32), emit_prefetch)
        if not s.optimized:
            s.zero_scratch()
        vecs = raw + [load(i, ln) for i in range(PRE, LV)]
        nvvm.barrier(b)
        ln_cmp = arith.cmpi(s.b, ICmp.UGT, ln, NL, int32)
        ln_minus_nl = arith.subi(b, ln, NL, int32)
        lo = s.sel(ln_cmp, ln_minus_nl, 0)
        live = lambda i: arith.cmpi(s.b, ICmp.ULT, NT * 4 * i, ln, int32)

        def convert(i, keys):             # 1: the keys (invalid positions 0, the init / local tokens +inf), the histogram of key >> 20
            keys = list(keys)
            for jj in range(4):
                off = NT * 4 * i + jj
                k = vecs[i][jj]
                ln_minus_off = arith.subi(b, ln, off, int32)
                valid = arith.cmpi(b, ICmp.SLT, t4, ln_minus_off, int32)
                if NI or NL:
                    pos = arith.addi(b, t4, off, int32)
                    pos_lt = arith.cmpi(s.b, ICmp.ULT, pos, NI, int32)
                    pos_cmp = arith.cmpi(s.b, ICmp.UGE, pos, lo, int32)
                    pos_any = s.any(pos_lt, pos_cmp)
                    k = s.sel(pos_any, 0x7F800000, k)
                k = s.sel(valid, s.order_key(k), 0)
                if s.optimized and cfg.get("FINE", W > 4096):
                    neg = arith.cmpi(b, ICmp.SGE, k, 0, int32)
                    digit = arith.shrui(b, k, 15, int32)
                    bias = s.sel(neg, 31744, 95232)
                    low = s.sel(neg, 0, 2048)
                    high = arith.addi(b, low, 2047, int32)
                    shifted = arith.subi(b, digit, bias, int32)
                    k_high = arith.minsi(b, high, arith.maxsi(b, shifted, low, int32), int32)
                else:
                    k_high = arith.shrui(b, k, 20, int32)
                k_scaled = arith.shli(b, k_high, 2, int32)
                s.red(valid, k_scaled)
                keys[4 * i + jj] = k
            return keys
        keys = s.over(LV, live, convert, [x for v in vecs for x in v])
        each = lambda step, state: s.each(keys, LV, live, step, state)
        nvvm.barrier(b)
        bin1, need1 = s.find_bin(HIST_OFF, K, NBIN)
        bin1_scaled = arith.shli(b, bin1, 2, int32)
        n1 = s.lds(bin1_scaled)
        if s.optimized and cfg.get("FINE", W > 4096):
            def coarse():
                off = arith.shli(b, thread_id, 4, int32)
                s.sts(b.dense(0, int32x4), off, int32x4)
                nvvm.barrier(b)

                def count(k, offset, state):
                    high = arith.shrui(b, k, 20, int32)
                    pos = arith.addi(b, t4, offset, int32)
                    s.red(arith.cmpi(b, ICmp.ULT, pos, ln, int32), arith.shli(b, high, 2, int32))
                    return state

                each(count, [])
                nvvm.barrier(b)
                digit, need = s.find_bin(HIST_OFF, K, NBIN)
                total = s.lds(arith.shli(b, digit, 2, int32))
                lo = arith.shli(b, digit, 20, int32)
                return [lo, arith.ori(b, lo, 0xFFFFF, int32), need, total]

            def fine():
                bias = s.sel(arith.cmpi(b, ICmp.ULT, bin1, 2048, int32), 31744, 95232)
                lo = arith.shli(b, arith.addi(b, bin1, bias, int32), 15, int32)
                return [lo, arith.ori(b, lo, 0x7FFF, int32), need1, n1]

            digit = arith.andi(b, bin1, 2047, int32)
            exact = arith.cmpi(b, ICmp.ULT, arith.subi(b, digit, 1, int32), 2046, int32)
            klo, khm, need1, n1 = b.if_(exact, fine, coarse, result_types=[int32]*4)
            bin1 = arith.shrui(b, klo, 20, int32)
            cs = arith.subi(b, K, need1, int32)
        else:
            cs = arith.subi(b, K, need1, int32)
            klo = arith.shli(b, bin1, 20, int32)
            khm = arith.ori(b, klo, 0xFFFFF, int32)

        def fast():
            # 2: the keys above the bin (sure) and inside it (candidates): per thread counts packed sure | candidates << 16, one block scan, the stores
            sure = lambda k: arith.cmpi(s.b, ICmp.UGT, k, khm, int32)

            def inside(k):
                k_cmp = arith.cmpi(s.b, ICmp.UGE, k, klo, int32)
                k_cmp_2 = arith.cmpi(s.b, ICmp.ULE, k, khm, int32)
                return s.all(k_cmp, k_cmp_2)

            def compute_packed(k, off, st):
                k_inside = inside(k)
                k_sure = sure(k)
                k_inc = s.inc(k_sure, st[0])
                return [s.inc(k_inside, k_inc, 65536)]

            packed, = each(compute_packed, [0])
            ex = s.warp_offset(packed, 0)

            def stage(k, off, st):
                at_sure, at_cand = st
                pos = arith.addi(b, t4, off, int32)
                b.if_(sure(k), lambda: s.sts(pos, at_sure))

                def emit_sts():
                    value_vec = vector.from_elements(b, [k, pos], int32x2)
                    return s.sts(value_vec, at_cand, int32x2)

                b.if_(inside(k), emit_sts)
                k_sure = sure(k)
                return [s.inc(k_sure, at_sure, 4), s.inc(inside(k), at_cand, 8)]
            ex_masked = arith.andi(b, ex, 65535, int32)
            ex_scaled = arith.shli(b, ex_masked, 2, int32)
            ex_scaled_index = arith.addi(b, ex_scaled, SL_OFF, int32)
            ex_high = arith.shrui(b, ex, 16, int32)
            ex_scaled_2 = arith.shli(b, ex_high, 3, int32)
            each(stage, [ex_scaled_index, arith.addi(b, ex_scaled_2, CAND_OFF, int32)])
            nvvm.barrier(b)
            # the page table entries of the sure positions are fetched now, their latency hides behind the radix rounds
            sel = []
            for k in range(K // NT):
                idx = arith.addi(b, thread_id, NT * k, int32)
                ok = arith.cmpi(s.b, ICmp.ULT, idx, cs, int32)
                idx_scaled = arith.shli(b, idx, 2, int32)
                pos_base = arith.addi(b, idx_scaled, SL_OFF, int32)
                idx_value = s.lds(pos_base)
                pos = s.sel(ok, idx_value, 0)
                sel.append((idx, ok, pos, s.pt_load(pos, ok)))

            def small_bin():
                if s.optimized:
                    return s.warp_rank(CAND_OFF, n1, need1, cs, 1)
                # Warp i ranks candidate i against one peer per lane. Equal
                # keys use staging order, so every selected slot has one writer.
                valid = arith.cmpi(b, ICmp.ULT, s.lane, n1, int32)
                offset = arith.shli(b, s.sel(valid, s.lane, 0), 3, int32)
                pair = s.lds(arith.addi(b, offset, CAND_OFF, int32), int32x2)
                peer, pos = words(b, pair, 2)

                def broadcast(x):
                    return nvvm.shfl_sync(b, nvvm.ShflKind.IDX, b.i32(-1), x, s.warp, b.i32(31), int32)

                key = broadcast(peer)
                position = broadcast(pos)
                before = arith.cmpi(b, ICmp.ULT, s.lane, s.warp, int32)
                greater = arith.cmpi(b, ICmp.UGT, peer, key, int32)
                same = arith.cmpi(b, ICmp.EQ, peer, key, int32)
                precedes = s.all(valid, s.any(greater, s.all(same, before)))
                rank = nvvm.redux_sync(b, nvvm.ReductionKind.ADD, s.sel(precedes, 1, 0), b.i32(-1), int32)
                keep = s.all(arith.cmpi(b, ICmp.EQ, s.lane, 0, int32),
                             arith.cmpi(b, ICmp.ULT, s.warp, n1, int32),
                             arith.cmpi(b, ICmp.ULT, rank, need1, int32))
                s.store(keep, arith.addi(b, cs, rank, int32), s.transform(position, keep))

            def radix():
                # 3: the candidates are ranked by two radix rounds (bits 19..10, then 9..0); thread t owns the slots t, t + 1024, ..
                cand = []
                for k in range(CAP // NT):
                    idx = arith.addi(b, thread_id, NT * k, int32)
                    ok = arith.cmpi(s.b, ICmp.ULT, idx, n1, int32)

                    def compute_ck():
                        idx_scaled = arith.shli(b, idx, 3, int32)
                        ck_base = arith.addi(b, idx_scaled, CAND_OFF, int32)
                        idx_value = s.lds(ck_base, int32x2)
                        return words(b, idx_value, 2)

                    candidate = compute_ck()
                    ck = s.sel(ok, candidate[0], 0)
                    cp = s.sel(ok, candidate[1], 0)
                    ck_high = arith.shrui(b, ck, 10, int32)
                    r2 = arith.andi(b, ck_high, 1023, int32)
                    r2_scaled = arith.shli(b, r2, 2, int32)
                    r2_off_index = arith.addi(b, r2_scaled, R2_OFF, int32)
                    s.red(ok, r2_off_index)
                    cand.append([ok, ck, r2, cp])
                for c_ in cand:
                    pv = s.pt_load(c_[3], c_[0])
                    cp = c_[3]
                    c_[3] = lambda keep, pv=pv, cp=cp: s.pt_fin(pv, cp, keep)
                s.rank(cand, need1, klo, cs)
            def larger():
                b.if_(arith.cmpi(b, ICmp.ULE, n1, 128, int32),
                      lambda: s.warp_rank(CAND_OFF, n1, need1, cs, 4), radix)

            b.if_(arith.cmpi(b, ICmp.ULE, n1, 32, int32), small_bin, larger if s.optimized else radix)
            for idx, ok, pos, pv in sel:
                s.store(ok, idx, s.pt_fin(pv, pos, ok))

        def slow():
            # the threshold bin holds more than CAP keys: the two radix rounds run over the registers, the selection is written from them
            def hist(lo_bits, test, k, st):
                k_test = test(k)
                k_high = arith.shrui(b, k, lo_bits, int32)
                k_masked = arith.andi(b, k_high, 1023, int32)
                k_scaled = arith.shli(b, k_masked, 2, int32)
                k_index = arith.addi(b, k_scaled, R2_OFF + (4096 if lo_bits == 0 else 0), int32)
                s.red(k_test, k_index)
                return st

            def emit_hist(k, off, st):

                def emit_all(k):
                    k_cmp = arith.cmpi(s.b, ICmp.UGE, k, klo, int32)
                    k_cmp_2 = arith.cmpi(s.b, ICmp.ULE, k, khm, int32)
                    return s.all(k_cmp, k_cmp_2)
                return hist(10, emit_all, k, st)

            each(emit_hist, [])
            nvvm.barrier(b)
            sb2, sneed2 = s.find_bin(R2_OFF, need1, 1024)
            bin1_shifted = arith.shli(b, bin1, 10, int32)
            prefix = arith.addi(b, bin1_shifted, sb2, int32)

            def emit_hist(k, off, st):

                def emit_cmp(k):
                    k_high = arith.shrui(b, k, 10, int32)
                    return arith.cmpi(s.b, ICmp.EQ, k_high, prefix, int32)
                return hist(0, emit_cmp, k, st)

            each(emit_hist, [])
            nvvm.barrier(b)
            sb3, sneed3 = s.find_bin(R2_OFF + 4096, sneed2, 1024)
            sb2_shifted = arith.shli(b, sb2, 10, int32)
            klo_bits = arith.ori(b, sb2_shifted, klo, int32)
            tk = arith.ori(b, klo_bits, sb3, int32)

            def compute_packed(k, off, st):
                k_cmp = arith.cmpi(s.b, ICmp.EQ, k, tk, int32)
                k_cmp_2 = arith.cmpi(s.b, ICmp.UGT, k, tk, int32)
                k_inc = s.inc(k_cmp_2, st[0])
                return [s.inc(k_cmp, k_inc, 65536)]

            packed, = each(compute_packed, [0])
            ex = s.warp_offset(packed, 2)
            gts = arith.andi(b, ex, 65535, int32)
            eqs = arith.shrui(b, ex, 16, int32)

            def put(k, off, st):          # the keys above tk to the first slots, the first sneed3 equal ones to the last
                lg, le = st
                gt = arith.cmpi(s.b, ICmp.UGT, k, tk, int32)
                eq = arith.cmpi(s.b, ICmp.EQ, k, tk, int32)
                rk = arith.addi(b, eqs, le, int32)
                rk_lt = arith.cmpi(s.b, ICmp.ULT, rk, sneed3, int32)
                rk_all = s.all(rk_lt, eq)
                keep = s.any(gt, rk_all)
                slot_base = arith.addi(b, gts, lg, int32)
                k_minus_sneed3 = arith.subi(b, K, sneed3, int32)
                slot_base_2 = arith.addi(b, k_minus_sneed3, rk, int32)
                slot = s.sel(gt, slot_base, slot_base_2)
                t4_index = arith.addi(b, t4, off, int32)
                t4_transform = s.transform(t4_index, keep)
                s.store(keep, slot, t4_transform)
                return [s.inc(gt, lg), s.inc(eq, le)]
            each(put, [0, 0])
        b.if_(arith.cmpi(s.b, ICmp.UGT, n1, CAP, int32), slow, fast)
    b.if_(arith.cmpi(s.b, ICmp.UGT, ln, K, int32), long, short)


def gen_topk_kernel(cfg, name="mla_topk"):
    b = KernelBuilder([GLOBAL_PTR] * 4)            # S, L, PT, OUT
    smem_ptr = b.smem_ptr(SMEM)
    block_x = b.read_block_x()
    select_row(Select(b, smem_ptr, *b.args, block_x, cfg["SS"], cfg["PTS"], optimized=True), cfg)
    return name, b.func(name, max_threads=NT), SMEM
