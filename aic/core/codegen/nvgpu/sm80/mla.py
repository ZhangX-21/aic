"""Fused split-KV MLA decode kernel for bf16 / fp16 on sm_80, built with the dialect builders (common/kernel.py KernelBuilder).

    out[b,h,:] = softmax_s(scale * q[b,h,:] . kv[b,s,:]) @ kv[b,s,:512]      q [B,H,576], kv [B,S,576], out [B,H,512]

kv is the latent cache (512) ++ the rope cache (64); the value is the latent part of the same rows, so one tile of kv in
shared memory serves both GEMMs. One CTA owns 16*NMT heads of one batch and one slice of the kv sequence (split-KV); a
second kernel merges the slices. Per kv tile of BS rows:
  1. every warp computes S = Q K^T for 8 of the BS columns (mma.m16n8k16, fp32 accumulate) and puts it in shared memory;
  2. every warp reads the full 16 x BS score block of its head tile, runs the online softmax (redundantly, it is cheap) and
     rebuilds P as bf16/fp16 A fragments (the C layout of m16n8 is the A layout of m16k16 after packing);
  3. every warp accumulates O[16 x 128] += P V for its own 128 latent columns (V read with ldmatrix.trans).
Global tiles move with a cp.async pipeline of `stages` stages; shared rows are padded by one 16-byte chunk so that
ldmatrix is bank-conflict free. SM100 reuses the builders with the target bound by the attention plan.
"""


from aic.core.codegen.dtypes import (
    F32X4_STRUCT, GLOBAL_PTR, SHARED_PTR, bfloat16, float16, float16x2, float32, float32x2, float32x4, int1,
    int32, int32x2, int64, llvm_struct,
)
from aic.core.codegen.nvgpu.common.intrinsics import bf16x2
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.sched.nvgpu.target import NvidiaTarget
from aic.core.dialects import arith, llvm, nvvm, vector
from aic.core.dialects.arith import ICmp
from aic.sched.nvgpu.common.attention import KV_ROWS, PADDED_ROW_BYTES, SCORE_STRIDE, shared_bytes

DC = 512
DR = 64
D = DC + DR
BS = KV_ROWS                      # kv rows per tile
ROW = D * 2                  # bytes of one kv / q row in global memory
RS = PADDED_ROW_BYTES                # padded shared row
SST = SCORE_STRIDE                     # floats per row of the shared score block
LOG2E = 1.4426950408889634


class MmaBuilder(KernelBuilder):
    """KernelBuilder for the sm_80 MLA kernels: i32 arithmetic with immediates, the dynamic shared memory addressed by i32 byte
    offsets, ldmatrix / mma.sync fragments (i32 registers holding two bf16 / f16), cp.async copies. mm: bf16 or f16."""

    def __init__(self, nargs, mm, smem=0):
        super().__init__([GLOBAL_PTR] * nargs)
        self.mm = mm
        self.sm = self.smem_ptr(smem) if smem else None

    def wide(self, base, index, scale):
        """global base + index (i32, unsigned) * scale bytes: mad.wide.u32"""
        index_i64 = arith.cast(self, index, int64)
        byte_offset = arith.muli(self, index_i64, self.i64(scale), int64)
        return self.gep(base, byte_offset)

    def sh(self, offset, imm=0):
        """the shared memory at the i32 byte offset `offset` (+ imm)"""
        p = self.gep(self.sm, offset, int32, SHARED_PTR)
        return self.gep(p, imm, pointer_type=SHARED_PTR) if imm else p

    def when(self, condition, body):
        """body() under scf.if when condition is an i1 value; unconditionally when it is None"""
        if condition is None:
            body()
            return
        self.if_(condition, lambda: (body(), None)[1])

    def cp16(self, dst, src):
        """cp.async.cg of 16 bytes from the global src to the shared offset dst"""
        dst_ptr = self.sh(dst)
        nvvm.cp_async_shared_global(self, dst_ptr, src, 16, nvvm.LoadCacheModifierKind.CG)

    def ldsm(self, offset, num, trans=False, imm=0):
        """ldmatrix.m8n8.x{num}(.trans) at the shared offset (+ imm): the warp's num i32 fragment registers"""
        s = llvm_struct(int32, count=num)
        offset_ptr = self.sh(offset, imm)
        v = nvvm.ldmatrix(self, offset_ptr, num, nvvm.MMALayout.COL if trans else nvvm.MMALayout.ROW, (8, 8),
                          nvvm.LdStMatrixEltType.B16, s)
        return [llvm.extractvalue(self, v, [k], s) for k in range(num)]

    def mma(self, a, bb, c):
        """mma.sync.m16n8k16.row.col.f32.{mm}.{mm}.f32: c (4 f32) + a (4 i32) * bb (2 i32)"""
        if self.mm == float16:
            a = [llvm.bitcast(self, x, int32, float16x2) for x in a]
            bb = [llvm.bitcast(self, x, int32, float16x2) for x in bb]
            ty = float16x2
            kw = {}
        else:
            ty = int32
            kw = dict(a_ptx_type=nvvm.MMATypes.BF16, b_ptx_type=nvvm.MMATypes.BF16)
        d = nvvm.mma_sync(self, a, bb, c, ty, ty, float32, F32X4_STRUCT, (16, 8, 16), nvvm.MMALayout.ROW, nvvm.MMALayout.COL, **kw)
        return [llvm.extractvalue(self, d, [k], F32X4_STRUCT) for k in range(4)]

    def pack(self, lo, hi):
        """cvt.rn.{bf16x2,f16x2}.f32 as an i32 word, lo in the low half"""
        if self.mm == bfloat16:
            return bf16x2(self, hi, lo)
        hi_convert_f32x2_to_f16x2 = nvvm.convert_f32x2_to_f16x2(self, hi, lo, rnd=nvvm.FPRoundingMode.RN)
        return llvm.bitcast(self, hi_convert_f32x2_to_f16x2, float16x2, int32)

    def ld2(self, offset, imm=0):
        offset_ptr = self.sh(offset, imm)
        v = self.ld(offset_ptr, float32x2, alignment=8, pointer_type=SHARED_PTR)
        return [vector.extract(self, v, [k], float32x2, float32) for k in range(2)]

    def st2(self, values, offset, imm=0):
        values_vec = vector.from_elements(self, values, float32x2)
        offset_ptr = self.sh(offset, imm)
        self.st(values_vec, offset_ptr, float32x2, alignment=8, pointer_type=SHARED_PTR)

    def shfl_bfly(self, x, k):
        return nvvm.shfl_sync(self, nvvm.ShflKind.BFLY, self.i32(-1), x, self.i32(k), self.i32(31), float32)

    def max(self, x, y):
        return arith.maxnumf(self, x, y, float32)

    def ex2(self, x):
        return nvvm.ex2(self, x, float32, ftz=True)

    def repeat(self, inits, body):
        """do { values = next } while (condition), where body(*values) returns (condition, next); inits: (value, type) pairs; returns
        the final values"""
        def before(*values):
            condition, nxt = body(*values)
            return (condition, *nxt)
        return self.while_(before, lambda *values: values, inits=inits, result_types=[t for _, t in inits])


def load_q(b, pq, qh0, HT, T, thread_id):
    """cp.async of the HT rows of Q starting at row qh0 into the padded rows at shared offset 0 (it joins kv tile 0's group)"""
    n = HT * 72
    for j in range(-(-n // T)):
        idx = arith.addi(b, thread_id, j * T, int32)
        row = arith.divui(b, idx, 72, int32)
        ch = arith.remui(b, idx, 72, int32)

        def copy(row=row, ch=ch):
            src_base = arith.addi(b, qh0, row, int32)
            pq_i64 = b.wide(pq, src_base, ROW)
            ch_offset = arith.muli(b, ch, 16, int32)
            ch_i64 = arith.cast(b, ch_offset, int64)
            src = b.gep(pq_i64, ch_i64)
            row_offset = arith.muli(b, row, RS, int32)
            ch_offset = arith.muli(b, ch, 16, int32)
            row_index = arith.addi(b, row_offset, ch_offset, int32)
            b.cp16(row_index, src)
        b.when(arith.cmpi(b, ICmp.ULT, idx, n, int32) if (j + 1) * T > n else None, copy)


class KvTiles:
    """The cp.async pipeline of the kv tiles of this CTA's split: `stages` stages of BS padded rows from shared offset kvb on;
    thread thread_id copies the 16-byte chunks thread_id + it * T of the 72-chunk rows. kv: the global address of the split's first row,
    ntl: its number of tiles (i32, at least 1)."""

    def __init__(self, b, T, thread_id, kv, kvb, stages, ntl):
        self.b = b
        self.stages = stages
        self.ntl = ntl
        self.stg = BS * RS
        # global rows are unpadded (ROW = 72 chunks), so chunk idx is at byte 16 idx: one base address per thread plus immediate
        # offsets, rather than one live 64-bit offset per chunk across the loop
        thread_id_offset = arith.muli(b, thread_id, 16, int32)
        thread_id_i64 = arith.cast(b, thread_id_offset, int64)
        self.kv = b.gep(kv, thread_id_i64)
        nit = -(-BS * 72 // T)
        self.plan = []
        for it in range(nit):
            idx = arith.addi(b, thread_id, it * T, int32)
            idx_offset = arith.muli(b, idx, 16, int32)
            idx_div_72 = arith.divui(b, idx, 72, int32)
            idx_offset_2 = arith.muli(b, idx_div_72, RS - ROW, int32)
            sdst_base = arith.addi(b, idx_offset, idx_offset_2, int32)
            sdst = arith.addi(b, sdst_base, kvb, int32)
            last = nit * T != BS * 72 and it == nit - 1
            self.plan.append((it * T * 16, sdst, arith.cmpi(b, ICmp.ULT, idx, BS * 72, int32) if last else None))
        for s in range(stages - 1):
            b.when(arith.cmpi(b, ICmp.ULT, s, ntl, int32) if s else None, lambda s=s: self.issue(b.i32(s), b.i32(s * self.stg)))
            nvvm.cp_async_commit_group(b)

    def issue(self, tile, stage):
        """cp.async kv tile `tile` (i32) into the stage at shared offset `stage` (i32, relative to kvb)"""
        b = self.b
        base = b.wide(self.kv, tile, BS * ROW)
        for goff, sdst, pr in self.plan:
            src = b.gep(base, goff) if goff else base

            def emit_cp16(src=src, sdst=sdst):
                sdst_index = arith.addi(b, sdst, stage, int32)
                return b.cp16(sdst_index, src)

            b.when(pr, emit_cp16)

    def _next(self, offset):
        b = self.b
        offset = arith.addi(b, offset, self.stg, int32)
        offset_uge_limit = arith.cmpi(b, ICmp.UGE, offset, self.stages * self.stg, int32)
        return arith.select(b, offset_uge_limit, b.i32(0), offset, int32)

    def loop(self, inits, body):
        """the tile loop (a do-while: every split has a tile): wait for tile i, prefetch tile i + stages - 1 into the stage written
        next, then body(rdo, *carried) -> next carried values (rdo: the shared offset of tile i's stage, relative to kvb).
        inits: the (value, type) pairs of the carried values; returns their final values."""
        b = self.b

        def step(i, rdo, wro, *carried):
            nvvm.cp_async_wait_group(b, self.stages - 2)
            nvvm.barrier(b)
            nxt = arith.addi(b, i, self.stages - 1, int32)
            b.when(arith.cmpi(b, ICmp.ULT, nxt, self.ntl, int32), lambda: self.issue(nxt, wro))
            nvvm.cp_async_commit_group(b)
            out = body(rdo, *carried)
            i = arith.addi(b, i, 1, int32)
            return arith.cmpi(b, ICmp.ULT, i, self.ntl, int32), [i, self._next(rdo), self._next(wro), *out]
        start = [(b.i32(0), int32), (b.i32(0), int32), (b.i32((self.stages - 1) * self.stg), int32)]
        return b.repeat(start + list(inits), step)[3:]


def online_softmax(b, xs, m, l):
    """The online softmax step of the rows g and g + 8 of a head tile: xs[r] the row's scaled scores held by this thread (the
    row's max is over the 4 lanes of a quad), m[r] / l[r] the running max and sum. Returns (p, alpha, m, l): the
    exponentials, the rescale factors of the old accumulators and the new max and sum."""
    p = [[], []]
    alpha = []
    m2 = []
    l2 = []
    for r in range(2):
        mx = xs[r][0]
        for x in xs[r][1:]:
            mx = b.max(mx, x)
        for k in (1, 2):
            mx = b.max(mx, b.shfl_bfly(mx, k))
        mr = b.max(m[r], mx)
        m_minus_mr = arith.subf(b, m[r], mr, float32)
        al = b.ex2(m_minus_mr)
        lr = None
        for x in xs[r]:
            x_minus_mr = arith.subf(b, x, mr, float32)
            e = b.ex2(x_minus_mr)
            # l * alpha + e0 is one fma: the bits of the kernel's results are those of ptxas contracting that mul / add pair
            lr = nvvm.fma(b, l[r], al, e, nvvm.FPRoundingMode.RN, float32) if lr is None else arith.addf(b, lr, e, float32)
            p[r].append(e)
        alpha.append(al)
        m2.append(mr)
        l2.append(lr)
    return p, alpha, m2, l2


def p_fragments(b, p, kk):
    """the A fragment (4 i32) of P for the k step kk (16 kv rows) of the m16n8k16 PV product"""
    return [b.pack(p[0][4 * kk], p[0][4 * kk + 1]), b.pack(p[1][4 * kk], p[1][4 * kk + 1]),
            b.pack(p[0][4 * kk + 2], p[0][4 * kk + 3]), b.pack(p[1][4 * kk + 2], p[1][4 * kk + 3])]


def scaled_rows(b, offset, scale_l2):
    """the scores of rows g and g + 8 held by this thread (columns 8j + 2t, 8j + 2t + 1) from the score block at the shared
    offset (of row g, column 2t), times scale * log2(e)"""
    return [[arith.mulf(b, v, scale_l2, float32) for j in range(BS // 8) for v in b.ld2(offset, r * 8 * SST * 4 + j * 32)] for r in range(2)]


def rescale(b, o, alpha):
    """the accumulators o (lists of 4: rows g, g, g + 8, g + 8) times the factors of their rows"""
    return [[arith.mulf(b, x, alpha[k // 2], float32) for k, x in enumerate(nt)] for nt in o]


def store_partials(b, po, pm, row0, col, o, m, l, first):
    """O (unnormalised, fp32) of the head rows row0 (g) and row0 + 8 at the columns col + 8 nt (o: one accumulator per nt),
    and (m, l) of the rows (the row sums summed over the quad) by the threads where `first` holds"""
    l = [arith.addf(b, x, b.shfl_bfly(x, 1), float32) for x in l]
    l = [arith.addf(b, x, b.shfl_bfly(x, 2), float32) for x in l]
    row0_offset = arith.muli(b, row0, DC, int32)
    oa_base = arith.addi(b, row0_offset, col, int32)
    oa = b.wide(po, oa_base, 4)
    for nt, c in enumerate(o):
        c_vec = vector.from_elements(b, c[:2], float32x2)
        b.st(c_vec, oa, float32x2, nt * 32, alignment=8)
        c_vec = vector.from_elements(b, c[2:], float32x2)
        b.st(c_vec, oa, float32x2, 8 * DC * 4 + nt * 32, alignment=8)
    ma = b.wide(pm, row0, 8)

    def ml():
        f2_vec = vector.from_elements(b, [m[0], l[0]], float32x2)
        b.st(f2_vec, ma, float32x2, alignment=8)
        f2_vec = vector.from_elements(b, [m[1], l[1]], float32x2)
        b.st(f2_vec, ma, float32x2, 64, alignment=8)
    b.when(first, ml)


def kernel_text(b, name, threads, min_blocks=None, *, chip="sm_80"):
    """min_blocks: the blocks per SM to plan registers for. The main kernels are shared-memory bound to 1, and say so: else ptxas
    fits them to the occupancy of 128 registers and stops keeping ldmatrix fragments in flight (1.2x per kv tile)."""
    NvidiaTarget(chip)
    return b.func(name, max_threads=threads, min_blocks=min_blocks)


def main_kernel(B, H, S, dt, nmt, stages, splits, scale, *, chip="sm_80"):
    """MLIR of the split-KV kernel. Returns (text, smem_bytes, block, grid)."""
    T = 128 * nmt
    HT = 16 * nmt
    ntiles = S // BS
    tps = -(-ntiles // splits)
    SCB = HT * RS                                   # score block, then the kv stages
    KVB = SCB + nmt * 16 * SST * 4
    smem = shared_bytes(HT, stages)
    b = MmaBuilder(4, dt, smem)
    pq, pkv, po, pm = b.args
    thread_x = b.read_thread_x()
    block_x = b.read_block_x()
    block_y = b.read_block_y()
    block_z = b.read_block_z()
    lane = arith.andi(b, thread_x, 31, int32)
    warp = arith.shrui(b, thread_x, 5, int32)
    mt = arith.shrui(b, warp, 2, int32)
    c = arith.andi(b, warp, 3, int32)
    g = arith.shrui(b, lane, 2, int32)
    t = arith.andi(b, lane, 3, int32)

    bb_offset = arith.muli(b, block_z, H, int32)
    hg_offset = arith.muli(b, block_y, HT, int32)
    load_q(b, pq, arith.addi(b, bb_offset, hg_offset, int32), HT, T, thread_x)
    bb_offset = arith.muli(b, block_z, S, int32)
    sp_offset = arith.muli(b, block_x, tps * BS, int32)
    kv_base = arith.addi(b, bb_offset, sp_offset, int32)
    kv = b.wide(pkv, kv_base, ROW)
    ntiles_const = b.i32(ntiles)
    sp_offset = arith.muli(b, block_x, tps, int32)
    ntiles_delta = arith.subi(b, ntiles_const, sp_offset, int32)
    ntl = arith.minui(b, ntiles_delta, tps, int32)
    tiles = KvTiles(b, T, thread_x, kv, KVB, stages, ntl)

    # per-lane ldmatrix / score offsets
    lane_masked = arith.andi(b, lane, 15, int32)
    lane_masked_2 = arith.andi(b, lane, 7, int32)
    lane_high = arith.shrui(b, lane, 3, int32)
    l15 = lane_masked
    l7 = lane_masked_2
    l3b = arith.andi(b, lane_high, 1, int32)
    lhi = arith.shrui(b, lane, 4, int32)
    mt_offset = arith.muli(b, mt, 16, int32)
    qa_base = arith.addi(b, mt_offset, l15, int32)
    rs_offset = arith.muli(b, qa_base, RS, int32)
    lhi_offset = arith.muli(b, lhi, 16, int32)
    qa = arith.addi(b, rs_offset, lhi_offset, int32)
    c_offset = arith.muli(b, c, 8, int32)
    ka_base = arith.addi(b, c_offset, l7, int32)
    rs_offset = arith.muli(b, ka_base, RS, int32)
    l3b_offset = arith.muli(b, l3b, 16, int32)
    ka_base_2 = arith.addi(b, rs_offset, l3b_offset, int32)
    ka = arith.addi(b, ka_base_2, KVB, int32)
    l3b_offset = arith.muli(b, l3b, 8, int32)
    va_base = arith.addi(b, l3b_offset, l7, int32)
    rs_offset = arith.muli(b, va_base, RS, int32)
    c_offset = arith.muli(b, c, 256, int32)
    lhi_offset = arith.muli(b, lhi, 16, int32)
    va_base_2 = arith.addi(b, c_offset, lhi_offset, int32)
    va_base_3 = arith.addi(b, rs_offset, va_base_2, int32)
    va = arith.addi(b, va_base_3, KVB, int32)
    mt_offset = arith.muli(b, mt, 16, int32)
    srow_base = arith.addi(b, mt_offset, g, int32)
    mt_offset_2 = arith.muli(b, srow_base, SST * 4, int32)
    srow = arith.addi(b, mt_offset_2, SCB, int32)
    c_offset = arith.muli(b, c, 8, int32)
    t_offset = arith.muli(b, t, 2, int32)
    sw_base = arith.addi(b, c_offset, t_offset, int32)
    c_offset_2 = arith.muli(b, sw_base, 4, int32)
    sw = arith.addi(b, srow, c_offset_2, int32)
    t_offset = arith.muli(b, t, 8, int32)
    sr = arith.addi(b, srow, t_offset, int32)
    scale_l2 = b.f32(scale * LOG2E)
    zero = b.f32(0.0)

    def tile(rdo, m0, m1, l0, l1, *flat):
        o = [list(flat[4 * k:4 * k + 4]) for k in range(16)]
        # S[16 x 8] = Q K^T over the 576 depth, four independent accumulators
        kb = arith.addi(b, rdo, ka, int32)
        vb = arith.addi(b, rdo, va, int32)
        acc = [[zero] * 4 for _ in range(4)]
        for ks in range(D // 16):
            acc[ks % 4] = b.mma(b.ldsm(qa, 4, imm=ks * 32), b.ldsm(kb, 2, imm=ks * 32), acc[ks % 4])

        def compute_sc(q):
            acc_sum = arith.addf(b, acc[0][q], acc[1][q], float32)
            acc_sum_2 = arith.addf(b, acc[2][q], acc[3][q], float32)
            return arith.addf(b, acc_sum, acc_sum_2, float32)

        sc = [compute_sc(q) for q in range(4)]
        b.st2(sc[:2], sw)
        b.st2(sc[2:], sw, 8 * SST * 4)
        nvvm.barrier(b)
        p, alpha, m, l = online_softmax(b, scaled_rows(b, sr, scale_l2), (m0, m1), (l0, l1))
        o = rescale(b, o, alpha)
        for kk in range(BS // 16):
            pa = p_fragments(b, p, kk)
            for ntp in range(8):
                bf = b.ldsm(vb, 4, trans=True, imm=kk * 16 * RS + ntp * 32)
                o[2 * ntp] = b.mma(pa, bf[0:2], o[2 * ntp])
                o[2 * ntp + 1] = b.mma(pa, bf[2:4], o[2 * ntp + 1])
        return [*m, *l] + [x for nt in o for x in nt]

    minus = b.f32(-1e30)
    res = tiles.loop([(minus, float32)] * 2 + [(zero, float32)] * 66, tile)
    m = res[0:2]
    l = res[2:4]
    o = [res[4 + 4 * k:8 + 4 * k] for k in range(16)]
    bb_offset = arith.muli(b, block_z, splits, int32)
    row0_base = arith.addi(b, bb_offset, block_x, int32)
    h_offset = arith.muli(b, row0_base, H, int32)
    hg_offset = arith.muli(b, block_y, HT, int32)
    mt_offset = arith.muli(b, mt, 16, int32)
    row0_base_2 = arith.addi(b, hg_offset, mt_offset, int32)
    row0_base_3 = arith.addi(b, row0_base_2, g, int32)
    row0 = arith.addi(b, h_offset, row0_base_3, int32)
    c_offset = arith.muli(b, c, 128, int32)
    t_offset = arith.muli(b, t, 2, int32)
    col = arith.addi(b, c_offset, t_offset, int32)
    c_eq = arith.cmpi(b, ICmp.EQ, c, 0, int32)
    t_eq = arith.cmpi(b, ICmp.EQ, t, 0, int32)
    store_partials(b, po, pm, row0, col, o, m, l, arith.andi(b, c_eq, t_eq, int1))
    return kernel_text(b, "mla_main", T, 1, chip=chip), smem, (T, 1, 1), (splits, H // HT, B)


def combine_kernel(B, H, splits, dt, *, chip="sm_80"):
    """out[b,h,:] = sum_s exp2(m_s - M) O_s / sum_s exp2(m_s - M) l_s; one 128-thread block per (h, b), 4 columns per thread."""
    b = MmaBuilder(3, dt)
    po, pm, pout = b.args
    thread_x = b.read_thread_x()
    block_x = b.read_block_x()
    block_y = b.read_block_y()
    bb_offset = arith.muli(b, block_y, splits * H, int32)
    base = arith.addi(b, bb_offset, block_x, int32)        # row index of split 0
    mrow = b.wide(pm, base, 8)
    mx = b.f32(-1e30)
    ms = []
    for s in range(splits):
        v = b.ld(mrow, float32x2, s * H * 8, alignment=8)
        m_ = vector.extract(b, v, [0], float32x2, float32)
        l_ = vector.extract(b, v, [1], float32x2, float32)
        mx = b.max(mx, m_)
        ms.append((m_, l_))
    den = b.f32(0.0)
    ws = []
    for m_, l_ in ms:
        m_minus_mx = arith.subf(b, m_, mx, float32)
        e = b.ex2(m_minus_mx)
        den = nvvm.fma(b, e, l_, den, nvvm.FPRoundingMode.RN, float32)
        ws.append(e)
    acc = [b.f32(0.0)] * 4
    col = arith.muli(b, thread_x, 4, int32)
    for s, e in enumerate(ws):
        base_index = arith.addi(b, base, s * H, int32)
        dc_offset = arith.muli(b, base_index, DC, int32)
        row = arith.addi(b, dc_offset, col, int32)
        po_i64 = b.wide(po, row, 4)
        v = b.ld(po_i64, float32x4, alignment=16)

        def compute_acc(k, x):
            v_element = vector.extract(b, v, [k], float32x4, float32)
            return nvvm.fma(b, e, v_element, x, nvvm.FPRoundingMode.RN, float32)

        acc = [compute_acc(k, x) for k, x in enumerate(acc)]
    inv = nvvm.rcp_approx_ftz_f(b, den)

    def compute_pk(k):
        acc_times_inv = arith.mulf(b, acc[k], inv, float32)
        acc_times_inv_2 = arith.mulf(b, acc[k + 1], inv, float32)
        return b.pack(acc_times_inv, acc_times_inv_2)

    pk = [compute_pk(k) for k in (0, 2)]
    bb_offset = arith.muli(b, block_y, H, int32)
    ob_base = arith.addi(b, bb_offset, block_x, int32)
    dc_offset = arith.muli(b, ob_base, DC, int32)
    ob = arith.addi(b, dc_offset, col, int32)
    pk_vec = vector.from_elements(b, pk, int32x2)
    pout_i64 = b.wide(pout, ob, 2)
    b.st(pk_vec, pout_i64, int32x2, alignment=8)
    return kernel_text(b, "mla_combine", 128, chip=chip), 0, (128, 1, 1), (H, B, 1)
