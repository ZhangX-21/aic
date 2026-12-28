"""C128 prefill compression and state updates for SM100."""
from aic.core.codegen.dtypes import (
    GLOBAL_PTR, SHARED_PTR, bfloat16x2, f32_hex, int8, float32, float32x2, int16, int32, int64
)
from aic.core.codegen.nvgpu.common.intrinsics import ftz_max
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.packing import round_bf16
from aic.core.dialects import arith, llvm, nvvm, vector
from aic.core.dialects.arith import ICmp
from aic.problems.hca.qkv_prep import page_bytes as nrs_page_bytes
from .cache import quant_pair, rotary_pair

SMEM_C = 3 * 2048 + 16  # Three FP32 statistics per thread and alignment slack
LOG2E = "0x3FB8AA3B"


def _helpers(b):
    """i64 byte offset (i32 index * bytes, zero or sign extended), pointer + offsets, the two floats of a v2 load"""

    def off(v, n, signed=False):
        v_i64 = (arith.extsi if signed else arith.extui)(b, v, int32, int64)
        return arith.muli(b, v_i64, n, int64)

    at = lambda pointer, *terms: _at(b, pointer, terms, off)

    def pair(pointer):
        value = b.ld(pointer, float32x2, alignment=8)
        return [vector.extract(b, value, [k], float32x2, float32) for k in range(2)]

    return off, at, pair


def _at(b, pointer, terms, off):
    """terms: byte counts (int), i64 offsets, or (i32 index, bytes[, signed])"""
    for t in terms:
        if isinstance(t, tuple):
            pointer_choice = off(*t)
        else:
            pointer_choice = t
        pointer = b.gep(pointer, pointer_choice)
    return pointer


def gen_c128c_kernel(name="c128_compress"):
    """Each CTA reduces 32 columns. Lane l owns column l in every warp.
    Keep eight rows per partial and the original serial FP32 merge order.
    """
    b = KernelBuilder([GLOBAL_PTR] * 5)
    BUF, IN, OUT, BIAS, PC = b.args
    off, at, _ = _helpers(b)
    f = b.f32
    sh = lambda offset: b.gep(smem, offset, int32, pointer_type=SHARED_PTR)

    def sub_exp(x, m):
        x_minus_m = nvvm.subf(b, x, m, float32, ftz=True)
        log2e_product = nvvm.mulf(b, x_minus_m, f(LOG2E), float32, ftz=True)
        return nvvm.ex2(b, log2e_product, float32, ftz=True)

    fma = lambda x, y, acc: nvvm.fma(b, x, y, acc if acc is not None else f(0.0), nvvm.FPRoundingMode.RN, float32, ftz=True)
    block_x = b.read_block_x()
    pid = arith.shrui(b, block_x, 4, int32)
    sid = arith.andi(b, block_x, 15, int32)
    plan = at(PC, (pid, 16))
    start = b.ld(plan, int32, alignment=4)
    packed = b.ld(plan, int32, 4, alignment=4)
    page = b.ld(plan, int32, 12, alignment=4)
    smem = b.smem_ptr(SMEM_C)

    def maximum(values):
        while len(values) > 1:
            values = [ftz_max(b, a, c) for a, c in zip(values[::2], values[1::2])]
        return values[0]

    def compress():

        ragged = arith.andi(b, packed, 65535, int32)
        blen = arith.shrui(b, packed, 16, int32)
        slice_ = off(sid, 128)
        out = at(OUT, slice_, (pid, 2048))
        buffered = at(BUF, slice_, (page, 128 * 4096, True))
        ragged_rows = at(IN, slice_, (ragged, 4096), -127 * 4096)      # window row j >= buffer_len is input row ragged - 127 + j
        nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)
        thread_x = b.read_thread_x()
        lane = arith.andi(b, thread_x, 31, int32)
        wid = arith.shrui(b, thread_x, 5, int32)
        bias_at = at(BIAS, slice_, (lane, 4), (wid, 8 * 2048))

        bias = [b.ld(bias_at, float32, offset=2048 * i, alignment=4) for i in range(8)]
        kv, score = [], []
        first = arith.shli(b, wid, 3, int32)
        for i in range(8):
            j = arith.addi(b, first, i, int32)
            prefix = arith.cmpi(b, ICmp.ULT, j, blen, int32)
            row = arith.select(b, prefix, buffered, ragged_rows, GLOBAL_PTR)
            src = at(row, (j, 4096), (lane, 4))
            kv.append(b.ld(src, float32, alignment=4))
            score.append(b.ld(src, float32, offset=2048, alignment=4))
        nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)
        scores = [nvvm.addf(b, x, y, float32, ftz=True) for x, y in zip(score, bias)]
        peak = maximum(scores)
        product, total = f(0.0), f(0.0)
        for value, logit in zip(kv, scores):
            e = sub_exp(logit, peak)
            product = fma(e, value, product)
            total = nvvm.addf(b, total, e, float32, ftz=True)
        slot = arith.shli(b, thread_x, 2, int32)
        for k, value in enumerate((peak, total, product)):
            ptr = sh(arith.addi(b, slot, 2048 * k, int32))
            b.st(value, ptr, float32, alignment=4, pointer_type=SHARED_PTR)
        nvvm.barrier(b)

        def merge():
            col = arith.shli(b, thread_x, 2, int32)

            def compute_lm(k, i):
                col_index = arith.addi(b, col, 2048 * k + 128 * i, int32)
                col_ptr = sh(col_index)
                return b.ld(col_ptr, float32, pointer_type=SHARED_PTR)

            lm = [compute_lm(0, i) for i in range(16)]
            ls = [compute_lm(1, i) for i in range(16)]
            lp = [compute_lm(2, i) for i in range(16)]
            g = maximum(lm)
            gs = None
            gp = None
            for i in range(16):
                e = sub_exp(lm[i], g)
                gs = fma(e, ls[i], gs)
                gp = fma(e, lp[i], gp)
            gp_over_gs = nvvm.divf(b, gp, gs, float32, approx=True, ftz=True)
            out_at = at(out, (thread_x, 4))
            b.st(gp_over_gs, out_at, float32, alignment=4)
        b.if_(arith.cmpi(b, ICmp.ULT, thread_x, 32, int32), merge)
    b.if_(arith.cmpi(b, ICmp.NE, start, -1, int32), compress)
    return name, b.func(name, 512, 2)


def gen_c128w_kernel(name="c128_write", *, threads=128):
    """256 threads per plan: warp k of the plan copies values 128 k .. 128 k + 127 of the 1024 of input row PW[0] into buffer row PW[1]"""
    b = KernelBuilder([GLOBAL_PTR] * 3)
    BUF, IN, PW = b.args
    off, at, _ = _helpers(b)
    block_x = b.read_block_x()
    block_x_offset = arith.muli(b, block_x, threads, int32)
    thread_x = b.read_thread_x()
    gt = arith.addi(b, block_x_offset, thread_x, int32)
    gt_masked = arith.andi(b, gt, 224, int32)
    part = off(gt_masked, 16)
    gt_high = arith.shrui(b, gt, 8, int32)
    plan = at(PW, (gt_high, 8))
    row = b.ld(plan, int32, alignment=4)

    def copy():
        slot = b.ld(plan, int32, 4, alignment=4)
        lane_id = b.read_lane_id()
        src = at(IN, part, (row, 4096), (lane_id, 8))
        dst = at(BUF, part, (slot, 4096, True), (lane_id, 8))
        nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)

        def compute_x(k):
            src_ptr = b.gep(src, 256 * k)
            return b.ld(src_ptr, int64, alignment=8)

        x = [compute_x(k) for k in range(2)]
        nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)
        for k in range(2):
            dst_ptr = b.gep(dst, 256 * k)
            b.st(x[k], dst_ptr, int64, alignment=8)
    b.if_(arith.cmpi(b, ICmp.NE, row, -1, int32), copy)
    return name, b.func(name, threads, 2048 // threads)


SMEM_N = 48


def gen_nrs_kernel(eps, page_bits, name="norm_rope_store"):
    """CTA n: compressed row n, thread t dims 2 t, 2 t + 1; warp 7 ropes the last 64 dims (bf16), warps 0 .. 6 quantize their 64 dims to e4m3 with a ue8m0 scale"""
    b = KernelBuilder([GLOBAL_PTR] * 6)
    KV, PC, Wt, FR, OL, CACHE = b.args
    off, at, pair = _helpers(b)
    i32 = b.i32
    i64 = b.i64
    f = b.f32
    sh = lambda offset: b.gep(smem, offset, int32, pointer_type=SHARED_PTR)
    thread_x = b.read_thread_x()
    block_x = b.read_block_x()
    lane = arith.andi(b, thread_x, 31, int32)
    wid = arith.shrui(b, thread_x, 5, int32)
    smem = b.smem_ptr(SMEM_N)
    plan = at(PC, (block_x, 16))
    start = b.ld(plan, int32, alignment=4)
    packed = b.ld(plan, int32, 4, alignment=4)

    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)
    # Even inactive plans have allocated KV rows. Overlap their reads with
    # the plan load but guard every indirect access and store below.
    kv_at = at(KV, (block_x, 2048), (thread_x, 8))
    x0, x1 = pair(kv_at)
    wt_at = at(Wt, (thread_x, 8))
    w0, w1 = pair(wt_at)

    def body():
        ragged = arith.andi(b, packed, 65535, int32)
        ol_at = at(OL, (ragged, 8))
        loc = b.ld(ol_at, int64, alignment=8)
        start_minus_ratio = arith.subi(b, start, 128, int32)
        freqs = at(FR, (start_minus_ratio, 256, True))
        rope = arith.cmpi(b, ICmp.EQ, wid, 7, int32)
        freqs_at = at(freqs, (lane, 8))
        f0, f1 = pair(freqs_at)
        x0_acc = nvvm.fma(b, x0, x0, f(0.0), nvvm.FPRoundingMode.RN, float32)
        ss = nvvm.fma(b, x1, x1, x0_acc, nvvm.FPRoundingMode.RN, float32)
        for d in (16, 8, 4, 2, 1):
            ss_peer = nvvm.shfl_sync(b, nvvm.ShflKind.BFLY, i32(-1), ss, i32(d), i32(31), float32)
            ss = arith.addf(b, ss, ss_peer, float32)

        def emit_st():
            wid_scaled = arith.shli(b, wid, 2, int32)
            wid_ptr = sh(wid_scaled)
            return b.st(ss, wid_ptr, float32, alignment=4, pointer_type=SHARED_PTR)

        b.if_(arith.cmpi(b, ICmp.EQ, lane, 0, int32), emit_st)
        nvvm.barrier(b)
        thread_id_scaled = arith.shli(b, thread_x, 2, int32)
        thread_id_masked = arith.andi(b, thread_id_scaled, 28, int32)
        thread_id_ptr = sh(thread_id_masked)
        v = b.ld(thread_id_ptr, float32, pointer_type=SHARED_PTR)
        for d in (4, 2, 1):
            v_peer = nvvm.shfl_sync(b, nvvm.ShflKind.BFLY, i32(-1), v, i32(d), i32(0x181F), float32)
            v = arith.addf(b, v, v_peer, float32)
        v_acc = nvvm.fma(b, v, f("0x3B000000"), f(f32_hex(eps)), nvvm.FPRoundingMode.RN, float32)
        norm = nvvm.rsqrt(b, v_acc, float32)

        def compute_d0(x, w):
            norm_times_x = arith.mulf(b, norm, x, float32)
            return arith.mulf(b, norm_times_x, w, float32)

        d0 = compute_d0(x0, w0)
        d1 = compute_d0(x1, w1)
        loc_high = arith.shrui(b, loc, page_bits, int64)
        loc_offset = arith.muli(b, loc_high, i64(nrs_page_bytes(page_bits)), int64)
        cache_addr = b.ptr_to_i64(CACHE)
        page = arith.addi(b, loc_offset, cache_addr, int64)
        slot = arith.andi(b, loc, (1 << page_bits) - 1, int64)
        nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)

        def rotate():
            word = rotary_pair(b, d0, d1, f0, f1, contract_real=False)
            value_row_ptr = row_ptr()
            value_at = at(value_row_ptr, (lane, 4), 448)
            b.st(word, value_at, bfloat16x2, alignment=4)

        def quantize():
            codes, biased = quant_pair(b, round_bf16(b, d0), round_bf16(b, d1))
            value_row_ptr = row_ptr()
            value_at = at(value_row_ptr, (thread_x, 2))
            b.st(codes, value_at, int16, alignment=2)
            scale_at_row_ptr = row_ptr(8)
            wid_i64 = arith.cast(b, wid, int64)
            wid_ptr = b.gep(scale_at_row_ptr, wid_i64)
            scale_at = b.gep(wid_ptr, 576 << page_bits)

            def emit_st():
                biased_high = arith.shrui(b, biased, 23, int32)
                biased_i8 = arith.cast(b, biased_high, int8)
                return b.st(biased_i8, scale_at, int8)

            b.if_(arith.cmpi(b, ICmp.EQ, lane, 0, int32), emit_st)

        def row_ptr(stride=576):
            """the token's value row (576 bytes per slot) or its scale bytes (8 per slot) in the page"""
            slot_offset = arith.muli(b, slot, stride, int64)
            page_index = arith.addi(b, slot_offset, page, int64)
            return llvm.inttoptr(b, page_index, int64, GLOBAL_PTR)
        b.if_(rope, rotate, quantize)
    b.if_(arith.cmpi(b, ICmp.NE, start, -1, int32), body)
    return name, b.func(name, 256, 8)
