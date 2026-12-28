"""Reduce up to 64 partial tiles in the SGLang Triton reduction order.

One lane per tile computes the exponential after the warp maxima merge.
The denominator uses a rounded partner product and a fused local product.
Lane zero publishes the low-half result of each warp. Even and odd rows
form separate adjacent-pair trees whose roots are added before division.
"""
from aic.core.codegen.dtypes import (
    GLOBAL_PTR, SHARED_PTR, bfloat16, bfloat16x2, bfloat16x4, float32, float32x2, float32x4, int1, int32,
)
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.nvgpu.common.memory import byte_offset
from aic.core.dialects import arith, math, nvvm, vector
from aic.core.dialects.arith import FCmp, ICmp


H = 16
D = 512
LOG2E = "0x3FB8AA3B"
SMEM = 1024


def gen_combine_local_kernel(plan, name="mla_combine_local"):
    b = KernelBuilder([GLOBAL_PTR] * 5)                       # PART, MAX, SUM, SINK, OUT
    thread_x = b.read_thread_x()
    combine_rows(b, b.args, b.read_block_x(), b.read_block_y(), b.read_block_z(), thread_x, b.smem_ptr(SMEM), plan.problem.tiles, plan.lane,
                 paired=plan.paired_columns, grouped=not plan.paired_columns)
    return name, b.func(name, max_threads=64), SMEM


def combine_rows(b, args, token_id, head_id, block, thread_id, shared, NT, DEN_LANE=0, barrier=None, *, paired=False, grouped=False):
    """The 64 threads thread_id of the combine of token token_id, head head_id, columns 128 block ..: args PART, MAX, SUM, SINK, OUT; shared: 1024 bytes of shared memory (!llvm.ptr<3>);
    barrier(): the barrier of the 64 threads (default bar.sync 0)."""
    PART, MAX, SUM, SINK, OUT = args
    barrier = barrier or (lambda: nvvm.barrier(b))
    i32 = b.i32
    f = b.f32

    def mad(x, y, z):
        x_offset = arith.muli(b, x, i32(y) if isinstance(y, int) else y, int32)
        return arith.addi(b, x_offset, z, int32)

    def at(base, index, n):
        return b.gep(base, byte_offset(b, index, n))

    sh = lambda offset: b.gep(shared, offset, int32, pointer_type=SHARED_PTR)

    def lds(offset, ty=float32):
        offset_ptr = sh(offset)
        return b.ld(offset_ptr, ty, pointer_type=SHARED_PTR)

    def sts(value, offset, ty=float32):
        offset_ptr = sh(offset)
        return b.st(value, offset_ptr, ty, pointer_type=SHARED_PTR)

    bfly = lambda v, d: nvvm.shfl_sync(b, nvvm.ShflKind.BFLY, i32(-1), v, i32(d), i32(31), float32)
    gt0 = lambda x: arith.cmpf(b, FCmp.OGT, x, f(0.0), float32)
    lane = arith.andi(b, thread_id, 31, int32)
    wid = arith.shrui(b, thread_id, 5, int32)
    tile = arith.shli(b, block, 7, int32)
    sink_at = at(SINK, head_id, 4)
    sink = b.ld(sink_at, float32)
    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)          # PDL: MAX / SUM / PART are the previous grid's (partial) output
    has_tile = arith.cmpi(b, ICmp.ULT, thread_id, NT, int32)
    token_id_mad = mad(token_id, NT, thread_id)
    stat = mad(token_id_mad, H, head_id)
    sum_at = at(SUM, stat, 4)
    den = b.ld_if(has_tile, sum_at, float32)
    max_at = at(MAX, stat, 4)
    mx = b.ld_if(has_tile, max_at, float32)
    if paired:
        # One thread owns two columns across all 64 rows.
        first = mad(arith.muli(b, token_id, NT, int32), H, head_id)
        offset = mad(thread_id, 2, mad(first, D, tile))
        va = at(PART, offset, 4)
        vals = [b.ld(b.gep(va, j * H * D * 4), float32x2, alignment=8) for j in range(NT)]
    else:
        # the values: 32 rows of 4 columns per thread, issued now, used after the statistics (rows wid + 2 j < 32 <= NT always exist)
        token_id_mad = mad(token_id, NT, wid)
        token_id_mad_2 = mad(token_id_mad, H, head_id)
        d_offset = arith.muli(b, token_id_mad_2, D, int32)
        va_base = arith.addi(b, d_offset, tile, int32)
        lane_mad = mad(lane, 4, va_base)
        va = at(PART, lane_mad, 4)
        vals = []
        rows = (NT + 1) // 2
        for j in range(rows):
            row = b.gep(va, 2 * j * H * D * 4)
            if 2 * j + 1 < NT:
                vec = b.ld(row, float32x4, alignment=16)
                vals.append([vector.extract(b, vec, [k], float32x4, float32) for k in range(4)])
            else:
                wid_index = arith.addi(b, wid, 2 * j, int32)
                wid_ult_nt = arith.cmpi(b, ICmp.ULT, wid_index, NT, int32)
                vals.append(b.ld_if(wid_ult_nt, row, float32, count=4))
    mxs = arith.select(b, gt0(den), mx, f("0xFF800000"), float32)
    m = nvvm.redux_sync(b, nvvm.ReductionKind.FMAX, mxs, i32(-1), float32)
    wa = arith.shli(b, wid, 2, int32)
    b.if_(arith.cmpi(b, ICmp.EQ, lane, 0, int32), lambda: sts(m, wa))
    barrier()

    # Each warp publishes one scalar. Both read the same aligned pair.
    def shared_pair(offset):
        values = lds(offset, float32x2)
        return [vector.extract(b, values, [i], float32x2, float32) for i in range(2)]

    m_max = arith.maxnumf(b, *shared_pair(0), float32)
    m = arith.maxnumf(b, m_max, sink, float32)
    m_abs = math.absf(b, m, float32)
    m_oeq_limit = arith.cmpf(b, FCmp.OEQ, m_abs, f("0x7F800000"), float32)
    m = arith.select(b, m_oeq_limit, f(0.0), m, float32)
    mxs_minus_m = arith.subf(b, mxs, m, float32)
    log2e_product = arith.mulf(b, mxs_minus_m, f(LOG2E), float32)
    factor = nvvm.ex2(b, log2e_product, float32)
    # the factors to shared memory [64 + t], then the denominator
    thread_id_scaled = arith.shli(b, thread_id, 2, int32)
    if grouped:
        # Each warp consumes one parity of the rows. Lay out its 32
        # weights contiguously so that one vector load supplies four.
        parity = arith.andi(b, thread_id, 1, int32)
        row = arith.shrui(b, thread_id, 1, int32)
        thread_id_scaled = mad(parity, 128, arith.shli(b, row, 2, int32))
    thread_id_index = arith.addi(b, thread_id_scaled, 64, int32)
    sts(factor, thread_id_index)
    prod = arith.mulf(b, factor, den, float32)
    # The denominator publication barrier also makes all factors visible.
    prod_bfly = bfly(prod, 16)
    s1 = math.fma(b, factor, den, prod_bfly, float32)
    for d_ in (8, 4, 2, 1):
        s1_bfly = bfly(s1, d_)
        s1 = arith.addf(b, s1, s1_bfly, float32)

    def publish_denominator():
        wa_plus_8 = arith.addi(b, wa, 8, int32)
        return sts(s1, wa_plus_8)

    b.if_(arith.cmpi(b, ICmp.EQ, lane, DEN_LANE, int32), publish_denominator)
    barrier()
    sx = arith.addf(b, *shared_pair(8), float32)
    sink_minus_m = arith.subf(b, sink, m, float32)
    log2e_product = arith.mulf(b, sink_minus_m, f(LOG2E), float32)
    sink_exp = nvvm.ex2(b, log2e_product, float32)
    dn = arith.addf(b, sink_exp, sx, float32)

    def reduce_pairs(values):
        while len(values) > 1:
            values = [arith.addf(b, values[i], values[i + 1], float32x2) for i in range(0, len(values), 2)]
        return values[0]

    if paired:
        products = []
        for j in range(NT):
            scale = lds(i32(64 + 4 * j))
            factors = vector.from_elements(b, [scale, scale], float32x2)
            products.append(arith.mulf(b, vals[j], factors, float32x2))
        # Match the two warp trees, including the final even + odd addition.
        root = reduce_pairs(products[::2] + products[1::2])
        sums = [vector.extract(b, root, [k], float32x2, float32) for k in range(2)]
    else:
        # products and the in-thread binary tree over the 32 rows of each column; thread of warp w reads F[w + 2 j] (a broadcast)

        def compute_fr(j):
            wa_index = arith.addi(b, wa, 64 + 8 * j, int32)
            return lds(wa_index)

        if grouped:
            fr = []
            for j in range(0, rows, 4):
                offset = mad(wid, 128, i32(64 + 4 * j))
                chunk = lds(offset, float32x4)
                fr.extend(vector.extract(b, chunk, [k], float32x4, float32) for k in range(min(4, rows - j)))
        else:
            fr = [compute_fr(j) for j in range(rows)]
        sums = []
        for q in range(2):       # column pairs (2 q, 2 q + 1): f32x2 adds (not contracted with the products, as in the library's SASS: FMUL then FADD2)

            def compute_lv(j):
                fr_times_vals = arith.mulf(b, fr[j], vals[j][2 * q], float32)
                fr_times_vals_2 = arith.mulf(b, fr[j], vals[j][2 * q + 1], float32)
                return vector.from_elements(b, [fr_times_vals, fr_times_vals_2], float32x2)

            lv = [compute_lv(j) for j in range(rows)]
            # Preserve the original tree and the sign of padded zeros.
            zero = vector.from_elements(b, [f(0.0), f(0.0)], float32x2)
            lv.extend([zero] * (32 - rows))
            root = reduce_pairs(lv)
            sums += [vector.extract(b, root, [k], float32x2, float32) for k in range(2)]
        # the two warps' trees added: warp 1 hands its sums to warp 0
        lane_scaled = arith.shli(b, lane, 4, int32)
        xa = arith.addi(b, lane_scaled, 512, int32)
        upper = arith.cmpi(b, ICmp.EQ, wid, 1, int32)

        def emit_sts():
            sums_vec = vector.from_elements(b, sums, float32x4)
            return sts(sums_vec, xa, float32x4)

        b.if_(upper, emit_sts)
        barrier()
    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)

    def finish():
        if not paired:
            ov = lds(xa, float32x4)
        dn_gt0 = gt0(dn)
        sink_une_limit = arith.cmpf(b, FCmp.UNE, sink, f("0x7F800000"), float32)
        ok = arith.andi(b, dn_gt0, sink_une_limit, int1)
        hs = []
        for c, sums_sum in enumerate(sums):
            if not paired:
                ov_element = vector.extract(b, ov, [c], float32x4, float32)
                sums_sum = arith.addf(b, sums_sum, ov_element, float32)
            r = nvvm.divf(b, sums_sum, dn, float32, full=True)
            r_bf16 = arith.truncf(b, r, float32, bfloat16)
            hs.append(arith.select(b, ok, r_bf16, b.const("0.0", bfloat16), bfloat16))
        token_id_mad = mad(token_id, H, head_id)
        d_offset = arith.muli(b, token_id_mad, D, int32)
        oa_base = arith.addi(b, d_offset, tile, int32)
        index = mad(thread_id, 2, oa_base) if paired else mad(lane, 4, oa_base)
        oa = at(OUT, index, 2)
        ty = bfloat16x2 if paired else bfloat16x4
        b.st(vector.from_elements(b, hs, ty), oa, ty, alignment=4 if paired else 8)
    if paired:
        finish()
    else:
        b.if_(arith.cmpi(b, ICmp.EQ, wid, 0, int32), finish)
