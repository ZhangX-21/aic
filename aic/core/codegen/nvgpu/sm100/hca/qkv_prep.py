"""aic version of sglang's JIT `ernie55_hca_qkv_prep_kernel` (kernels/jit/csrc/ernie55/hca_qkv_prep.cuh, page sizes 128 and 256, int64 positions, PDL), bit for bit: the arithmetic
follows the PTX nvcc writes for it with the JIT's flags (-O3, no fast math; tests/modules/hca/ref_ptx/hca_qkv_prep.ptx, the int64 entry).
Grid 2 T CTAs of 256 threads: CTA T + b is the q role of token b (RMSNorm of qkv_a[b, :1024] with q_norm, round to bf16, mxfp8 groups of 32: q [T, 1024] e4m3 and
sf [T, 32] ue8m0), CTA b < T the k role (RMSNorm of qkv_a[b, 1024:1536] with kv_norm, rope on the last 64 values, fp8 groups of 64 with ue8m0 scales into the SWA
cache page of out_loc[b]). Arguments X (qkv_a), QW, Q, SF, KVW, FREQS [max_pos, 64] f32, POS int64, LOC int32, CACHE."""
from aic.core.codegen.dtypes import (
    GLOBAL_PTR, SHARED_PTR, bfloat16, bfloat16x2, f32_hex, float32, int1, int16, int16x4, int32, int64, int8, int32x4,
)
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.packing import bf16_halves, words
from aic.core.dialects import arith, math, nvvm, vector
from aic.core.dialects.arith import ICmp
from aic.problems.hca.qkv_prep import PAGE_BITS, PAGE_BYTES, page_bytes
from .cache import quant_pair, rotary_pair


def _ops(b):
    """i32 -> i64, pointer + the sum of (i32 value, bytes) terms and int offsets, shared pointer + i32 / int offset"""

    def at(pointer, *terms):
        for term in terms:
            if isinstance(term, int):
                pointer = b.gep(pointer, term)
            else:
                term_i64 = arith.cast(b, term[0], int64)
                term_offset = arith.muli(b, term_i64, term[1], int64)
                pointer = b.gep(pointer, term_offset)
        return pointer
    sh = lambda base, offset: b.gep(base, offset, int32, pointer_type=SHARED_PTR) if not isinstance(offset, int) else b.gep(base, offset, pointer_type=SHARED_PTR)
    return at, sh


def _butterfly(b, v, shifts, clamp=31):
    for d in shifts:
        v_peer = nvvm.shfl_sync(b, nvvm.ShflKind.BFLY, b.i32(-1), v, b.i32(d), b.i32(clamp), float32)
        v = arith.addf(b, v, v_peer, float32)
    return v


def _sumsq(b, s):
    """the thread's square sum of the 8 values s (pairs lo, hi): fma(lo, lo, hi * hi) per pair, added in turn"""
    acc = None
    for i in range(4):
        s_product = arith.mulf(b, s[2 * i + 1], s[2 * i + 1], float32)
        pair = nvvm.fma(b, s[2 * i], s[2 * i], s_product, nvvm.FPRoundingMode.RN, float32)
        acc = pair if acc is None else arith.addf(b, acc, pair, float32)
    return acc


def _q_quant(b, s, wv, tot, HID, eps):
    """the 8 values s of the thread (4 lanes form a group of 32) normalised by the row's square sum tot, times the weight words wv, rounded to bf16, scaled
    by the group's ue8m0 exponent: (the 4 e4m3 pairs as four packed 16-bit words, the biased exponent as f32)"""
    f = b.f32
    rs_const = f(f32_hex(eps))
    tot_ratio = nvvm.divf(b, tot, f(float(HID)), float32, rnd=nvvm.FPRoundingMode.RN)
    eps_sum = arith.addf(b, rs_const, tot_ratio, float32)
    rs = nvvm.rsqrt(b, eps_sum, float32)
    n = []
    for i in range(4):
        for x, w in zip(s[2 * i:2 * i + 2], bf16_halves(b, wv[i])):
            rs_times_x = arith.mulf(b, rs, x, float32)
            w_product = arith.mulf(b, w, rs_times_x, float32)
            w_bf16 = arith.truncf(b, w_product, float32, bfloat16)
            n.append(arith.extf(b, w_bf16, bfloat16, float32))
    mx = None
    for i in range(4):
        n_abs = math.absf(b, n[2 * i], float32)
        n_abs_2 = math.absf(b, n[2 * i + 1], float32)
        m2 = arith.maxnumf(b, n_abs, n_abs_2, float32)
        mx = arith.maxnumf(b, m2, f(0.0), float32) if mx is None else arith.maxnumf(b, mx, m2, float32)
    for d in (2, 1):
        mx_peer = nvvm.shfl_sync(b, nvvm.ShflKind.BFLY, b.i32(-1), mx, b.i32(d), b.i32(0x1C1F), float32)
        mx = arith.maxnumf(b, mx, mx_peer, float32)
    mx_max = arith.maxnumf(b, mx, f("0x2EDBE6FF"), float32)
    mx_product = arith.mulf(b, mx_max, f("0x3B124925"), float32)
    lg = math.ceil(b, nvvm.log2(b, mx_product, float32), float32)
    lg_sum = arith.addf(b, lg, f(127.0), float32)
    lg_max = arith.maxnumf(b, lg_sum, f(0.0), float32)
    be = arith.minnumf(b, lg_max, f(254.0), float32)
    be_diff = arith.subf(b, f(127.0), be, float32)
    inv = nvvm.ex2(b, be_diff, float32)

    def clamp(x):
        inv_times_x = arith.mulf(b, inv, x, float32)
        inv_max = arith.maxnumf(b, inv_times_x, f(-448.0), float32)
        return arith.minnumf(b, inv_max, f(448.0), float32)

    def compute_code(i):
        n_clamp = clamp(n[2 * i + 1])
        n_clamp_2 = clamp(n[2 * i])
        return nvvm.convert_f32x2_to_f8x2(b, n_clamp, n_clamp_2, rnd=nvvm.FPRoundingMode.RN, sat=nvvm.SaturationMode.SATFINITE)

    codes = [compute_code(i) for i in range(4)]
    return vector.from_elements(b, codes, int16x4), be


def _byte(b, be):
    be_fptoui = arith.fptoui(b, be, float32, int32)
    return arith.cast(b, be_fptoui, int8)


def q_role(b, args, problem, eps, cta, thread_id, base):
    """The q role of token cta (i32) by the 256 threads thread_id: threads < HID / 8 hold 8 values each; base: 256 bytes of shared memory. args X, QW, Q, SF."""
    X, QW, Q, SF = args
    HID = problem.hidden
    XS = problem.stride
    NW = HID // 256              # warps holding q values
    at, sh = _ops(b)
    lane = arith.andi(b, thread_id, 31, int32)
    wid = arith.shrui(b, thread_id, 5, int32)
    xa = at(X, (cta, XS * 2), (thread_id, 16))
    wa = at(QW, (thread_id, 16))
    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)
    b.if_(arith.cmpi(b, ICmp.UGE, thread_id, HID // 8, int32), lambda: nvvm.exit(b))
    xv = words(b, b.ld(xa, int32x4, alignment=16))
    wv = words(b, b.ld(wa, int32x4, alignment=16))
    s = [h for word in xv for h in bf16_halves(b, word)]
    acc = _butterfly(b, _sumsq(b, s), (16, 8, 4, 2, 1))
    lane_eq_0 = arith.cmpi(b, ICmp.EQ, lane, 0, int32)
    wid_ult_nw = arith.cmpi(b, ICmp.ULT, wid, NW, int32)

    def emit_st():
        wid_scaled = arith.shli(b, wid, 2, int32)
        base_ptr = sh(base, wid_scaled)
        return b.st(acc, base_ptr, float32, alignment=4, pointer_type=SHARED_PTR)

    b.if_(arith.andi(b, lane_eq_0, wid_ult_nw, int1), emit_st)
    nvvm.barrier(b)

    def quantize():
        # Each active warp reads the four nonnegative partials. Repeating
        # [0,1,2,3] preserves the old XOR 2,1 tree without a second CTA barrier.
        part = arith.andi(b, lane, NW - 1, int32)
        offset = arith.shli(b, part, 2, int32)
        v = b.ld(sh(base, offset), float32, pointer_type=SHARED_PTR)
        total = _butterfly(b, v, (2, 1), 0x1C1F)
        codes, be = _q_quant(b, s, wv, total, HID, eps)
        q_at = at(Q, (cta, HID), (thread_id, 8))
        b.st(codes, q_at, int16x4, alignment=8)
        thread_id_masked = arith.andi(b, thread_id, 3, int32)

        def emit_st():
            scale_byte = _byte(b, be)
            thread_id_high = arith.shrui(b, thread_id, 2, int32)
            scale_ptr = at(SF, (cta, HID // 32), (thread_id_high, 1))
            return b.st(scale_byte, scale_ptr, int8)

        b.if_(arith.cmpi(b, ICmp.EQ, thread_id_masked, 0, int32), emit_st)
    quantize()


def k_role(b, args, problem, eps, token, thread_id, base, named=False, *, page_bits=PAGE_BITS):
    """The k role of `token` (i32) by the 256 threads thread_id (warp 7 ropes the last 64 values, warps 0 .. 6 quantize theirs); base: shared memory (the warp sums at
    base + 128 .. 160). named: the CTA barrier is the named barrier 2 of 256 threads (the CTA has more threads). args X, KVW, FR, POS, LOC, CACHE."""
    X, KVW, FR, POS, LOC, CACHE = args
    HID = problem.hidden
    XS = problem.stride
    at, sh = _ops(b)
    i32 = b.i32
    f = b.f32
    lane = arith.andi(b, thread_id, 31, int32)
    wid = arith.shrui(b, thread_id, 5, int32)
    ka = at(X, (token, XS * 2), HID * 2, (thread_id, 4))
    kw = at(KVW, (thread_id, 4))
    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)
    pos_at = at(POS, (token, 8))
    pos = b.ld(pos_at, int64, alignment=8)
    pos_i32 = arith.cast(b, pos, int32, src=int64)
    pos_i64 = arith.extsi(b, pos_i32, int32, int64)
    pos_offset = arith.muli(b, pos_i64, 256, int64)
    freqs = b.gep(FR, pos_offset)
    rope = arith.cmpi(b, ICmp.EQ, wid, 7, int32)
    freqs_at = at(freqs, (lane, 8))
    f0, f1 = b.ld_if(rope, freqs_at, float32, count=2)
    loc_at = at(LOC, (token, 4))
    loc = b.ld(loc_at, int32, alignment=4)
    ka_value = b.ld(ka, int32, alignment=4)
    x0, x1 = bf16_halves(b, ka_value)
    kw_value = b.ld(kw, int32, alignment=4)
    k0, k1 = bf16_halves(b, kw_value)
    x0_acc = nvvm.fma(b, x0, x0, f(0.0), nvvm.FPRoundingMode.RN, float32)
    ss = _butterfly(b, nvvm.fma(b, x1, x1, x0_acc, nvvm.FPRoundingMode.RN, float32), (16, 8, 4, 2, 1))

    def emit_st():
        wid_scaled = arith.shli(b, wid, 2, int32)
        wid_index = arith.addi(b, wid_scaled, 128, int32)
        base_ptr = sh(base, wid_index)
        return b.st(ss, base_ptr, float32, alignment=4, pointer_type=SHARED_PTR)

    b.if_(arith.cmpi(b, ICmp.EQ, lane, 0, int32), emit_st)
    if named:
        nvvm.barrier(b, barrier_id=i32(2), number_of_threads=i32(256))
    else:
        nvvm.barrier(b)
    thread_id_scaled = arith.shli(b, thread_id, 2, int32)
    thread_id_masked = arith.andi(b, thread_id_scaled, 28, int32)
    thread_id_index = arith.addi(b, thread_id_masked, 128, int32)
    base_ptr = sh(base, thread_id_index)
    v = _butterfly(b, b.ld(base_ptr, float32, pointer_type=SHARED_PTR), (4, 2, 1), 0x181F)
    v_acc = nvvm.fma(b, v, f("0x3B000000"), f(f32_hex(eps)), nvvm.FPRoundingMode.RN, float32)
    norm = nvvm.rsqrt(b, v_acc, float32)

    def compute_d0(x, w):
        norm_times_x = arith.mulf(b, norm, x, float32)
        return arith.mulf(b, norm_times_x, w, float32)

    d0 = compute_d0(x0, k0)
    d1 = compute_d0(x1, k1)

    def store():
        loc_high = arith.shrui(b, loc, page_bits, int32)
        page = at(CACHE, (loc_high, page_bytes(page_bits)))
        slot = arith.andi(b, loc, (1 << page_bits) - 1, int32)
        row = at(page, (slot, 576))

        def rotate():
            im_pair = rotary_pair(b, d0, d1, f0, f1, contract_real=True)
            row_at = at(row, (lane, 4), 448)
            b.st(im_pair, row_at, bfloat16x2, alignment=4)

        def quantize():
            packed_pair, biased = quant_pair(b, d0, d1)
            row_at = at(row, (thread_id, 2))
            b.st(packed_pair, row_at, int16, alignment=2)
            scale_at = at(page, (slot, 8), (wid, 1), 576 << page_bits)

            def emit_st():
                biased_high = arith.shrui(b, biased, 23, int32)
                biased_i8 = arith.cast(b, biased_high, int8)
                return b.st(biased_i8, scale_at, int8)

            b.if_(arith.cmpi(b, ICmp.EQ, lane, 0, int32), emit_st)
        b.if_(rope, rotate, quantize)
    b.if_(arith.cmpi(b, ICmp.SGE, loc, 0, int32), store)


def gen_qkv_prep_kernel(plan, q_eps, kv_eps, name="hca_qkv_prep"):
    b = KernelBuilder([GLOBAL_PTR] * 9)
    X, QW, Q, SF, KVW, FR, POS, LOC, CACHE = b.args
    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)
    nvvm.prefetch(b, POS, GLOBAL_PTR, level=nvvm.PrefetchCacheLevel.L2)
    block = b.read_block_x()
    thread = b.read_thread_x()
    base = b.smem_ptr(plan.shared)
    p = plan.problem
    b.if_(arith.cmpi(b, ICmp.ULT, block, p.tokens, int32),
          lambda: k_role(b, (X, KVW, FR, POS, LOC, CACHE), p, kv_eps, block, thread, base,
                         page_bits=p.page_size.bit_length() - 1),
          lambda: q_role(b, (X, QW, Q, SF), p, q_eps, arith.subi(b, block, p.tokens, int32), thread, base))
    return name, b.func(name, max_threads=plan.threads)


def qnorm_quant(b, problem, eps, NQ, PITCH, ATOM, qt, smem, sfa_off, scr_off, cta, X, QW, QO, SFO):
    """Four warps per query row. Scratch at scr_off is reused by the GEMM accumulators."""
    M, HID, XS = problem.tokens, problem.hidden, problem.stride
    assert HID == 1024 and NQ % 32 == 0 and NQ // 32 >= 4
    R = (NQ // 32) // 4               # rows per round
    NR = -(-M // R)                   # rounds: row = rnd * R + grp
    at, sh = _ops(b)
    i32 = b.i32
    wq = arith.shrui(b, qt, 5, int32)
    lane = arith.andi(b, qt, 31, int32)
    grp = arith.shrui(b, wq, 2, int32)
    w4 = arith.andi(b, wq, 3, int32)
    w4_scaled = arith.shli(b, w4, 5, int32)
    t = arith.addi(b, w4_scaled, lane, int32)
    grp_scaled = arith.shli(b, grp, 5, int32)
    slot = arith.addi(b, grp_scaled, scr_off, int32)
    working = arith.cmpi(b, ICmp.ULT, grp, R, int32)
    leader = arith.cmpi(b, ICmp.EQ, lane, 0, int32)
    qw_at = at(QW, (t, 16))
    wv = b.ld_if(working, qw_at, count=4)
    rows = [arith.addi(b, grp, rnd * R, int32) for rnd in range(NR)]
    in_rows = [arith.cmpi(b, ICmp.ULT, row, M, int32) for row in rows]

    def compute_x(row, ok):
        working_masked = arith.andi(b, working, ok, int1)
        x_at = at(X, (row, XS * 2), (t, 16))
        return b.ld_if(working_masked, x_at, count=4)

    xs = [compute_x(row, ok) for row, ok in zip(rows, in_rows)]
    ss = [[h for word in xv for h in bf16_halves(b, word)] for xv in xs]
    for rnd in range(NR):              # first level: warp butterfly, lane 0 of each of the row's 4 warps stores its sum
        def first(rnd=rnd):
            acc = _butterfly(b, _sumsq(b, ss[rnd]), (16, 8, 4, 2, 1))

            def emit_st():
                w4_scaled = arith.shli(b, w4, 2, int32)
                slot_index = arith.addi(b, slot, w4_scaled, int32)
                slot_index_2 = arith.addi(b, slot_index, rnd * R * 32, int32)
                smem_ptr = sh(smem, slot_index_2)
                return b.st(acc, smem_ptr, float32, alignment=4, pointer_type=SHARED_PTR)

            b.if_(leader, emit_st)
        b.if_(arith.andi(b, working, in_rows[rnd], int1), first)
    nvvm.barrier(b, barrier_id=i32(1), number_of_threads=i32(NQ))

    def quantize_rows():
        # Repeat four warp sums in each lane quartet as in q_role.
        part = arith.andi(b, lane, 3, int32)
        offset = arith.shli(b, part, 2, int32)
        partial = arith.addi(b, slot, offset, int32)
        j = arith.shrui(b, t, 4, int32)
        g4 = arith.andi(b, arith.shrui(b, t, 2, int32), 3, int32)
        ch0 = arith.shrui(b, t, 1, int32)
        t_masked = arith.andi(b, t, 3, int32)
        quarter = arith.cmpi(b, ICmp.EQ, t_masked, 0, int32)
        t_masked = arith.andi(b, t, 1, int32)
        half = arith.shli(b, t_masked, 3, int32)
        for rnd in range(NR):
            def row_out(rnd=rnd):
                row = rows[rnd]
                slot_index = arith.addi(b, partial, rnd * R * 32, int32)
                smem_ptr = sh(smem, slot_index)
                v = b.ld(smem_ptr, float32, pointer_type=SHARED_PTR)
                tot = _butterfly(b, v, (2, 1), 0x1C1F)
                codes, be = _q_quant(b, ss[rnd], wv, tot, HID, eps)
                # resident A: atom j, row `row`, 16 byte chunk ch0 ^ row, byte (t & 1) * 8; scale byte of group t >> 2
                ch0_xor = arith.xori(b, ch0, row, int32)
                chunk = arith.andi(b, ch0_xor, 7, int32)
                j_offset = arith.muli(b, j, ATOM, int32)
                row_shifted = arith.shli(b, row, 7, int32)
                a_at_base = arith.addi(b, j_offset, row_shifted, int32)
                chunk_scaled = arith.shli(b, chunk, 4, int32)
                a_at_base_2 = arith.addi(b, a_at_base, chunk_scaled, int32)
                a_at = arith.addi(b, a_at_base_2, half, int32)
                smem_ptr = sh(smem, a_at)
                b.st(codes, smem_ptr, int16x4, alignment=8, pointer_type=SHARED_PTR)
                byte = _byte(b, be)
                row_offset = arith.muli(b, row, PITCH, int32)
                sf_at_base = arith.addi(b, row_offset, j, int32)
                row_scaled = arith.shli(b, sf_at_base, 2, int32)
                sf_at_base_2 = arith.addi(b, row_scaled, g4, int32)
                sf_at = arith.addi(b, sf_at_base_2, sfa_off, int32)

                def emit_st():
                    smem_ptr = sh(smem, sf_at)
                    return b.st(byte, smem_ptr, int8, pointer_type=SHARED_PTR)

                b.if_(quarter, emit_st)

                def prequant():        # CTA 0: the prequant tensors of hca_qkv_prep (q codes, scales) for the other readers (the gate GEMM)
                    qo_at = at(QO, (row, HID), (t, 8))
                    b.st(codes, qo_at, int16x4, alignment=8)

                    def emit_st():
                        t_high = arith.shrui(b, t, 2, int32)
                        sfo_at = at(SFO, (row, HID // 32), (t_high, 1))
                        return b.st(byte, sfo_at, int8)

                    b.if_(quarter, emit_st)
                b.if_(arith.cmpi(b, ICmp.EQ, cta, 0, int32), prequant)
            b.if_(in_rows[rnd], row_out)
    b.if_(working, quantize_rows)
