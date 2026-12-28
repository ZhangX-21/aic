"""SM100 attention tiles and score operations shared by HCA and MLA."""

from aic.core.codegen.dtypes import (
    SHARED_PTR, float16x2, float32, float32x2, float32x4, int1, int16, int32, int32x4, int64, int8, int8x2, vector as vector_type,
)
from aic.core.codegen.nvgpu.common.intrinsics import bf16x2
from aic.core.codegen.nvgpu.common.memory import byte_offset
from aic.core.codegen.nvgpu.sm100.tcgen05_gemm_ops import allocate_tmem, deallocate_tmem, tmem_ptr_from_column
from aic.core.codegen.packing import bf16_halves
from aic.core.dialects import arith, llvm, nvvm, vector
from aic.core.dialects.arith import FCmp, ICmp


DESC_HI = (1 << 46) | ((1024 >> 4) << 32) | (2 << 61)


def idesc(M, N):
    return (1 << 4) | (1 << 7) | (1 << 10) | ((N >> 3) << 17) | ((M >> 4) << 24)


BT = 64
H = 16
D = 512
ROPE = 64
NOPE = D - ROPE
LOG2E = "0x3FB8AA3B"
NEG_INF = "0xFF800000"
INF = "0x7F800000"
DESC_A_PV = 0x4000404002000000        # kv^T as the A operand (MN-major, 128 byte swizzle, LBO 8192, SBO 1024)
DESC_B_PV = 0xC000401000000000        # P [64, 16], 32 byte swizzle, SBO 256
IDESC_PV = 0x08058490


def _i64(value):
    """an unsigned 64-bit constant as the signed value of the same bits"""
    return value - (1 << 64) if value >= 1 << 63 else value


def byte_offset_fn(b):
    """Build unsigned 64-bit byte offsets from 32-bit indices."""

    def wide(v, n=1):
        return arith.cast(b, v, int64) if n == 1 else byte_offset(b, v, n)

    return wide


def lanes(b, v):
    return [vector.extract(b, v, [k], float32x2, float32) for k in range(2)]


def bfly(b, x, d, ty=float32):
    return nvvm.shfl_sync(b, nvvm.ShflKind.BFLY, b.i32(-1), x, b.i32(d), b.i32(31), ty)


def tree(b, values, ty=float32x2):
    """the binary tree of neighbour sums (the order of the library's f32x2 adds)"""
    while len(values) > 1:
        values = [arith.addf(b, values[k], values[k + 1], ty) for k in range(0, len(values), 2)]
    return values[0]


def dequant_fp8(b, word, scale):
    """the 4 e4m3 of the word times the f32 scale (mul.rn.f32x2 of the two values of each half) as two bf16x2 words, the low half first"""
    s2 = vector.from_elements(b, [scale, scale], float32x2)
    out = []
    for half in (0, 16):
        if half:
            pair_choice = arith.shrui(b, word, half, int32)
        else:
            pair_choice = word
        pair = arith.cast(b, pair_choice, int16)
        h_bits = llvm.bitcast(b, pair, int16, int8x2)
        h = nvvm.convert_f8x2_to_f16x2(b, h_bits)
        h_bits = arith.extf(b, h, float16x2, float32x2)
        h_times_s2 = arith.mulf(b, h_bits, s2, float32x2)
        lo, hi = lanes(b, h_times_s2)
        out.append(bf16x2(b, hi, lo))
    return out


def smem_desc(b, base, offset, hi):
    """the shared memory descriptor of the tile at base + offset: ((address & 0x3FFFF) >> 4) | hi"""
    base_addr = llvm.ptrtoint(b, base, SHARED_PTR, int32)
    base_i64 = arith.cast(b, base_addr, int64)
    address = arith.addi(b, base_i64, offset, int64)
    address_masked = arith.andi(b, address, 0x3FFFF, int64)
    address_high = arith.shrui(b, address_masked, 4, int64)
    return arith.ori(b, address_high, b.i64(_i64(hi)), int64)


def mma(b, column, a, b_, idesc_, accumulate):
    column_ptr = tmem_ptr_from_column(b, column)
    nvvm.tcgen05_mma(b, column_ptr, a, b_, b.i32(idesc_), b.const(int(accumulate), int1), nvvm.Tcgen05MMAKind.F16, nvvm.CTAGroup.CTA_1)


def score_mmas(b, tmem, da, db, atoms, heads, bar):
    """scores[64, heads] = A . B^T over `atoms` K atoms (4 MMAs of K = 16 each), then the commit to the mbarrier (one thread)"""
    add = lambda d, n: arith.addi(b, d, n, int64)
    for kk in range(atoms * 4):
        atom, step = divmod(kk, 4)
        mma(b, tmem, add(da, atom * (BT * 128 >> 4) + step * 2), add(db, atom * (heads * 128 >> 4) + step * 2), idesc(BT, heads), kk > 0)
    nvvm.tcgen05_commit(b, bar, group=nvvm.CTAGroup.CTA_1)


def load_scores(b, tmem, wid):
    """Read eight raw FP32 scores per lane after the MMA completion fence."""
    wid_shifted = arith.shli(b, wid, 21, int32)
    ta = arith.addi(b, wid_shifted, tmem, int32)
    ta_ptr = tmem_ptr_from_column(b, ta)
    raw = nvvm.tcgen05_ld(b, ta_ptr, nvvm.Tcgen05LdStShape.SHAPE_16X32BX2, vector_type(8, int32), offset=b.i64(8))
    nvvm.tcgen05_wait(b, nvvm.Tcgen05WaitKind.LOAD)
    return raw, ta


def alloc_tmem(b, slot, bar, thread_id, columns):
    """warp 0 allocates `columns` of tensor memory (its address to the shared `slot`), thread 0 initializes the mbarrier `bar`"""
    def alloc():
        allocate_tmem(b, slot, columns, nvvm.CTAGroup.CTA_1)

    def init():
        nvvm.mbarrier_init(b, bar, b.i32(1))
        nvvm.fence_mbarrier_init(b)
    b.if_(arith.cmpi(b, ICmp.ULT, thread_id, 32, int32), alloc)
    b.if_(arith.cmpi(b, ICmp.EQ, thread_id, 0, int32), init)


def sync_slot(b, slot):
    """the block barrier between tensor memory work, then the tensor memory address from the shared `slot`"""
    nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.BEFORE_THREAD_SYNC)
    nvvm.barrier(b)
    nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC)
    return b.ld(slot, int32, pointer_type=SHARED_PTR)


def free_tmem(b, thread_id, tmem, columns):
    nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.BEFORE_THREAD_SYNC)
    nvvm.barrier(b)

    b.if_(arith.cmpi(b, ICmp.ULT, thread_id, 32, int32), lambda: deallocate_tmem(b, tmem, columns, nvvm.CTAGroup.CTA_1))


class AttnTile:
    """One CTA (128 threads) attending 16 heads over a tile of 64 keys of `atoms` K atoms (the HCA tile: 8, the MLA tile with its rope atom: 9). Shared memory (1024
    aligned): A = the keys as swizzled K-major atoms, B = q as atoms of 16 rows, P_hi, P_lo = [64, 16] bf16 with the 32 byte swizzle (2048 each), the cross-warp
    max / sum buffers, the validity bytes, the mbarrier and the tensor memory slot. Tensor memory: score columns 0..15, output columns 16..79 (4 blocks of 16)."""

    def __init__(self, atoms):
        self.atoms = atoms
        self.A = 0
        self.B = atoms * BT * 128
        self.PHI = self.B + atoms * H * 128
        self.PLO = self.PHI + 2048
        self.RED = self.PLO + 2048            # [2][4 warps][16 columns] f32: max, sum
        self.VALID = self.RED + 512           # 64 bytes
        self.BAR = self.VALID + 64
        self.SLOT = self.BAR + 16
        self.SMEM = self.SLOT + 16 + 1024

    def setup(self, b, base, thread_id):
        """the tensor memory (128 columns) and the mbarrier"""
        sh = lambda offset: b.gep(base, offset, int32, pointer_type=SHARED_PTR)
        alloc_tmem(b, sh(self.SLOT), sh(self.BAR), thread_id, 128)

    def sync_tmem(self, b, base):
        return sync_slot(b, b.gep(base, self.SLOT, int32, pointer_type=SHARED_PTR))

    def attend(self, b, base, thread_id, tmem, tile, scale, outs, *, early_stats=False):
        """With the keys in A, q in B and the validity bytes written (and a barrier since): scores = K q^T * scale (invalid rows -inf), the column max (0 when
        all invalid), p = exp(s - max) as ex2((s - max) * log2e), the column sum, P as bf16 hi + lo, P V over the 512 nope columns -> PART[tile, h, 0:512] f32,
        MAX and SUM are FP32 tile statistics."""
        PART, MAX, SUM = outs
        i32 = b.i32
        i64 = b.i64
        f = b.f32
        wide = byte_offset_fn(b)

        def at(pointer, index, n):
            index_i64 = wide(index, n)
            return b.gep(pointer, index_i64)

        sh = lambda offset: b.gep(base, offset, int32, pointer_type=SHARED_PTR)

        def sts(value, offset, ty=int32x4):
            offset_ptr = sh(offset)
            return b.st(value, offset_ptr, ty, alignment=16 if ty in (int32x4, float32x4) else None, pointer_type=SHARED_PTR)

        def lds(offset, ty=float32):
            offset_ptr = sh(offset)
            return b.ld(offset_ptr, ty, pointer_type=SHARED_PTR)

        bar = sh(self.BAR)
        leader = arith.cmpi(b, ICmp.EQ, thread_id, 0, int32)
        wid = arith.shrui(b, thread_id, 5, int32)
        lane = arith.andi(b, thread_id, 31, int32)
        add = lambda d, n: arith.addi(b, d, n, int64)
        da = smem_desc(b, base, self.A, DESC_HI)
        db = smem_desc(b, base, self.B, DESC_HI)
        b.if_(leader, lambda: score_mmas(b, tmem, da, db, self.atoms, H, bar))
        b.wait_parity(bar, i32(0))
        nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC)
        raw, ta = load_scores(b, tmem, wid)
        raw = arith.bitcast(b, raw, vector_type(8, int32), vector_type(8, float32))
        # softmax; thread (warp w, lane l) holds row 16 w + l % 16, columns 8 (l / 16) .. +7
        lane_high = arith.shrui(b, lane, 4, int32)
        wid_offset = arith.muli(b, wid, 16, int32)
        lane_masked = arith.andi(b, lane, 15, int32)
        half = lane_high
        rows = arith.addi(b, wid_offset, lane_masked, int32)
        valid_base = arith.addi(b, rows, self.VALID, int32)
        rows_value = lds(valid_base, int8)
        valid = arith.cmpi(b, ICmp.NE, rows_value, b.const(0, int8), int8)

        def compute_sc(k):
            raw_element = vector.extract(b, raw, [k], vector_type(8, float32), float32)
            scale_product = arith.mulf(b, raw_element, f(scale), float32)
            return arith.select(b, valid, scale_product, f(NEG_INF), float32)

        sc = [compute_sc(k) for k in range(8)]
        wid_offset = arith.muli(b, wid, 64, int32)
        half_offset = arith.muli(b, half, 32, int32)
        red_base = arith.addi(b, wid_offset, half_offset, int32)
        red = arith.addi(b, red_base, self.RED, int32)      # my warp's slot of the 16 columns, half selects 8 of them
        lane_masked = arith.andi(b, lane, 15, int32)
        head = arith.cmpi(b, ICmp.EQ, lane_masked, 0, int32)
        quad = lambda v: vector.from_elements(b, v, float32x4)

        def reduce(combine, values, offset):
            """Combine the 16 lanes of each column, then over the 4 warps through shared memory at RED + offset; the warps' values in order"""
            part = []
            for v in values:
                for d in (8, 4, 2, 1):
                    peer = bfly(b, v, d)
                    v = combine(v, peer)
                part.append(v)

            def store_partials():
                for k in range(2):
                    part_quad = quad(part[4 * k:4 * k + 4])
                    red_index = arith.addi(b, red, offset + 16 * k, int32)
                    sts(part_quad, red_index, float32x4)

            b.if_(head, store_partials)
            nvvm.barrier(b)
            half_offset = arith.muli(b, half, 32, int32)
            rd = arith.addi(b, half_offset, self.RED + offset, int32)

            def compute_lds(k, w):
                rd_index = arith.addi(b, rd, w * 64 + 4 * k, int32)
                return lds(rd_index)

            return [[compute_lds(k, w) for w in range(4)] for k in range(8)]
        mx = []
        for v in reduce(lambda x, y: arith.maxnumf(b, x, y, float32), sc, 0):
            m = v[0]
            for x in v[1:]:
                m = arith.maxnumf(b, m, x, float32)
            m_oeq_neg_inf = arith.cmpf(b, FCmp.OEQ, m, f(NEG_INF), float32)
            mx.append(arith.select(b, m_oeq_neg_inf, f(0.0), m, float32))

        def compute_prob(k):
            sc_minus_mx = arith.subf(b, sc[k], mx[k], float32)
            log2e_product = arith.mulf(b, sc_minus_mx, f(LOG2E), float32)
            return nvvm.ex2(b, log2e_product, float32)

        prob = [compute_prob(k) for k in range(8)]
        # the cross-warp sum of the four partial sums, ((w0 + w2) + (w1 + w3)) as the butterfly over the lanes of the library's PTX does

        def compute_dsum(v):
            v_sum = arith.addf(b, v[0], v[2], float32)
            v_sum_2 = arith.addf(b, v[1], v[3], float32)
            return arith.addf(b, v_sum, v_sum_2, float32)

        dsum = [compute_dsum(v) for v in reduce(lambda x, y: arith.addf(b, x, y, float32), prob, 256)]
        # P as bf16 hi + lo (the rounding error of hi), [64 keys][16 heads] with a 32 byte swizzle (the chunk `half` of the row flipped by bit 2 of the row)
        hi_w = []
        lo_w = []
        for m in range(4):
            hw = bf16x2(b, prob[2 * m + 1], prob[2 * m])
            hf0, hf1 = bf16_halves(b, hw)
            hi_w.append(hw)
            prob_minus_hf1 = arith.subf(b, prob[2 * m + 1], hf1, float32)
            prob_minus_hf0 = arith.subf(b, prob[2 * m], hf0, float32)
            lo_w.append(bf16x2(b, prob_minus_hf1, prob_minus_hf0))
        rows_offset = arith.muli(b, rows, 32, int32)
        rows_high = arith.shrui(b, rows, 2, int32)
        rows_masked = arith.andi(b, rows_high, 1, int32)
        half_xor = arith.xori(b, rows_masked, half, int32)
        rows_scaled = arith.shli(b, half_xor, 4, int32)
        pa = arith.addi(b, rows_offset, rows_scaled, int32)
        hi_w_vec = vector.from_elements(b, hi_w, int32x4)
        pa_index = arith.addi(b, pa, self.PHI, int32)
        sts(hi_w_vec, pa_index)
        lo_w_vec = vector.from_elements(b, lo_w, int32x4)
        pa_index = arith.addi(b, pa, self.PLO, int32)
        sts(lo_w_vec, pa_index)
        nvvm.fence_proxy(b, nvvm.ProxyKind.ASYNC_SHARED, space=nvvm.SharedSpace.SHARED_CTA)
        nvvm.barrier(b)
        nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC)
        # P V over the 512 nope columns: 4 blocks of 128 rows of D, 4 K steps of 16 keys, P_hi first (acc off for the first step), then P_lo
        dka = smem_desc(b, base, self.A, DESC_A_PV)
        dhi = smem_desc(b, base, self.PHI, DESC_B_PV)
        dlo = smem_desc(b, base, self.PLO, DESC_B_PV)

        def pv():
            for pas, dbase in ((0, dhi), (1, dlo)):
                for m in range(4):
                    column = arith.addi(b, tmem, 16 + 16 * m, int32)
                    for ks in range(4):
                        mma(b, column, add(dka, m * 1024 + ks * 128), add(dbase, ks * 32), IDESC_PV, pas > 0 or ks > 0)
            nvvm.tcgen05_commit(b, bar, group=nvvm.CTAGroup.CTA_1)
        b.if_(leader, pv)

        def store_stats():
            # the column max and sum: lanes 0 and 16 of warp 0
            tile_offset = arith.muli(b, tile, H, int32)
            half_offset = arith.muli(b, half, 8, int32)
            stat = arith.addi(b, tile_offset, half_offset, int32)
            wid_eq_0 = arith.cmpi(b, ICmp.EQ, wid, 0, int32)
            writer = arith.andi(b, wid_eq_0, head, int1)
            for values, base_ptr in ((mx, MAX), (dsum, SUM)):
                sa = at(base_ptr, stat, 4)
                for k in range(2):
                    sa_ptr = b.gep(sa, 16 * k)
                    b.st_if(writer, values[4 * k:4 * k + 4], sa_ptr)

        # Independent of PV. Publication still follows the final CTA barrier.
        if early_stats:
            store_stats()
        b.wait_parity(bar, i32(1))
        nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC)
        ta_plus_16 = arith.addi(b, ta, 16, int32)
        ta_ptr = tmem_ptr_from_column(b, ta_plus_16)
        out = nvvm.tcgen05_ld(b, ta_ptr, nvvm.Tcgen05LdStShape.SHAPE_32X32B, vector_type(64, int32))
        nvvm.tcgen05_wait(b, nvvm.Tcgen05WaitKind.LOAD)
        out = [vector.extract(b, out, [j], vector_type(64, int32), int32) for j in range(64)]
        # PART[tile, h, d] with d = 128 m + thread_id (thread = tensor memory lane), register j = 16 m + h
        tile_offset = arith.muli(b, tile, H * D, int32)
        pa_base = arith.addi(b, tile_offset, thread_id, int32)
        pa = at(PART, pa_base, 4)
        for j in range(64):
            m, h = divmod(j, 16)
            b.st(out[j], pa, int32, offset=(h * D + 128 * m) * 4, alignment=4)
        if not early_stats:
            store_stats()
