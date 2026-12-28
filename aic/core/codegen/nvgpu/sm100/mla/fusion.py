"""MLA chain specializations for 1600-column latents and 16 query heads."""
from aic.core.codegen.dtypes import (
    GLOBAL_PTR, SHARED_PTR, float32, int1, int32, int32x2, int32x4, int64,
    vector as vector_type,
)
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.nvgpu.common.memory import byte_offset, load_aligned_shared, store_aligned_shared
from aic.core.codegen.packing import bf16_halves, words
from aic.core.dialects import arith, nvvm, vector
from aic.core.dialects.arith import ICmp
from aic.core.codegen.dtypes import int16x2
from aic.core.codegen.nvgpu.common.intrinsics import bf16x2, fmin_xorsign_abs
from aic.core.codegen.packing import as_float, pack_pair
from aic.core.dialects import math

D = 512
ROPE = 64
NG = 4
NOPE_BYTES = D + 4 * NG  # 528
ROPE_BYTES = ROPE * 2  # 128
OFF_NORM = 0
OFF_ROPE = D * 2                                 # 1024
OFF_NP = OFF_ROPE + ROPE_BYTES  # 1152
OFF_RP = OFF_NP + NOPE_BYTES  # 1680
SMEM = 2048


def warp_row_sum(b, total, *, ftz=False):
    for distance in (16, 8, 4, 2, 1):
        peer = nvvm.shfl_sync(b, nvvm.ShflKind.BFLY, b.i32(-1), total, b.i32(distance), b.i32(31), float32)
        total = nvvm.addf(b, total, peer, float32, ftz=True) if ftz else arith.addf(b, total, peer, float32)
    return total


def rmsnorm512_words(b, values, weights, eps):
    """One warp normalizes 512 values. Preserve the two independent FMA chains per lane."""
    acc = [b.f32(0.0), b.f32(0.0)]
    for i, x in enumerate(values):
        acc[i % 2] = math.fma(b, x, x, acc[i % 2], float32)
    total = arith.addf(b, *acc, float32)
    total = warp_row_sum(b, total)
    mean = math.fma(b, total, b.f32(1.0 / 512), b.f32(eps), float32)
    inv = nvvm.rsqrt(b, mean, float32)

    def scaled(i):
        product = arith.mulf(b, values[i], weights[i], float32)
        return arith.mulf(b, inv, product, float32)

    return [bf16x2(b, scaled(i + 1), scaled(i)) for i in range(0, 16, 2)]


def rotate_bf16x8(b, packed, coefficients):
    """Rotate four adjacent BF16 pairs using the cosine and sine rows of the RoPE64 cache."""
    def load(offset):
        data = b.ld(coefficients, int32x4, offset, alignment=16)
        return [as_float(b, word) for word in words(b, data)]

    cos = load(0)
    sin = load(128)
    out = []
    for word, c, s in zip(packed, cos, sin, strict=True):
        x, y = bf16_halves(b, word)
        ys = arith.mulf(b, y, s, float32)
        real = math.fma(b, x, c, arith.negf(b, ys, float32), float32)
        xs = arith.mulf(b, x, s, float32)
        imag = math.fma(b, y, c, xs, float32)
        out.append(bf16x2(b, imag, real))
    return vector.from_elements(b, out, int32x4)


def rotate_in_place(b, ptr, table, pos, lane_bytes):
    """Rotate one aligned vector at a prevalidated, uniquely owned head address."""
    offset = arith.addi(b, arith.muli(b, pos, 256, int64), lane_bytes, int64)
    data = words(b, b.ld(ptr, int32x4, alignment=16))
    b.st(rotate_bf16x8(b, data, b.gep(table, offset)), ptr, int32x4, alignment=16)


def quantize_nope_word(b, values):
    """Quantize four non-rotary KV values per lane using one FP32 scale per warp."""
    peak = math.absf(b, values[0], float32)
    for value in values[1:]:
        peak = arith.maxnumf(b, peak, math.absf(b, value, float32), float32)
    peak = nvvm.redux_sync(b, nvvm.ReductionKind.FMAX, peak, b.i32(-1), float32)
    scale = nvvm.divf(b, peak, b.f32(448.0), float32, full=True)
    inverse = nvvm.divf(b, b.f32(1.0), scale, float32, full=True)
    clipped = []
    for value in values:
        scaled = arith.mulf(b, inverse, value, float32)
        clipped.append(fmin_xorsign_abs(b, scaled, b.f32(448.0)))
    pairs = [nvvm.convert_f32x2_to_f8x2(b, clipped[i + 1], clipped[i],
                                        rnd=nvvm.FPRoundingMode.RN, sat=nvvm.SaturationMode.SATFINITE)
             for i in (0, 2)]
    return pack_pair(b, pairs, int16x2), scale


def emit_kvprep(*, plan):
    name = "mla_kvprep_query" if plan.with_query else "mla_kvprep"
    if plan.problem.parts:
        name = "mla_kvprep_parts"
    b = KernelBuilder([GLOBAL_PTR] * (8 if plan.with_query else 6))
    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)
    if plan.with_query:
        def query():
            _, _, table, positions, _, _, src, dst = b.args
            _rotate_heads(b, src, table, positions, dst)

        store = arith.cmpi(b, ICmp.EQ, b.read_block_y(), 0, int32)
        b.if_(store, lambda: _store_kv(b, plan.problem), query)
    else:
        _store_kv(b, plan.problem)
    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)
    return name, b.func(name, max_threads=plan.block[0])


def _store_kv(b, p):
    XS, KVS, EPS = p.stride, p.cache_stride, p.eps
    KOFF, ROFF = p.hidden, p.hidden + D
    parts = p.parts
    QKV, KVW, CS, POS, OUT0, OUT1 = b.args[:6]

    def at(base, index, n, extra=0):
        base_ptr = b.gep(base, byte_offset(b, index, n))
        return b.gep(base_ptr, extra)

    smem = b.smem_ptr(SMEM)

    def sh(index, n, offset):
        index_offset = arith.muli(b, index, n, int32)
        sh_base = arith.addi(b, index_offset, offset, int32)
        return b.gep(smem, sh_base, int32, pointer_type=SHARED_PTR)

    thread_x = b.read_thread_x()
    block_x = b.read_block_x()
    lane = arith.andi(b, thread_x, 31, int32)
    warp = arith.shrui(b, thread_x, 5, int32)
    v8 = vector_type(8, int32)
    v4 = int32x4
    # Warp 0 reads both inputs after the producer completes.
    norm_warp = arith.cmpi(b, ICmp.EQ, warp, 0, int32)

    def emit_ld():
        kvw_at = at(KVW, thread_x, 32)
        return b.ld(kvw_at, v8, alignment=32)

    wvec = b.if_(norm_warp, emit_ld, lambda: b.dense(0, v8), result_types=[v8])

    if not parts:
        if p.loc64:
            loc = b.ld(at(OUT1, block_x, 8), int64, alignment=8)
        else:
            loc = arith.extsi(b, b.ld(at(OUT1, block_x, 4), int32, alignment=4), int32, int64)

    def norm():                             # warp 0: RMSNorm512 of qkv[tok, KOFF:KOFF+512] -> shared memory (as gen_rmsnorm512_kernel)
        wv = [h for w_ in words(b, wvec, 8) for h in bf16_halves(b, w_)]

        def compute_xv():
            qkv_at = at(QKV, block_x, XS * 2, KOFF * 2)
            thread_id_i64 = arith.cast(b, thread_x, int64)
            thread_id_offset = arith.muli(b, thread_id_i64, 32, int64)
            qkv_ptr = b.gep(qkv_at, thread_id_offset)
            qkv_value = b.ld(qkv_ptr, v8, alignment=32)
            return words(b, qkv_value, 8)

        xv = [h for w_ in compute_xv() for h in bf16_halves(b, w_)]
        out = rmsnorm512_words(b, xv, wv, EPS)
        sa = sh(thread_x, 32, OFF_NORM)
        out_vec = vector.from_elements(b, out[:4], v4)
        store_aligned_shared(b, out_vec, sa, v4)
        out_vec = vector.from_elements(b, out[4:], v4)
        sa_ptr = b.gep(sa, 16, pointer_type=SHARED_PTR)
        store_aligned_shared(b, out_vec, sa_ptr, v4)
    b.if_(norm_warp, norm)

    def rope():                             # warp 1, lanes 0..7: GPT-J rope of qkv[tok, ROFF + 8 lane : +8] -> shared memory (as the k side of gen_rope64_kernel)
        pos_at = at(POS, block_x, 8)
        pos = b.ld(pos_at, int64, alignment=8)
        lane_i64 = arith.cast(b, lane, int64)
        lane16 = arith.muli(b, lane_i64, 16, int64)
        qkv_at = at(QKV, block_x, XS * 2, ROFF * 2)
        qkv_ptr = b.gep(qkv_at, lane16)
        qkv_value = b.ld(qkv_ptr, v4, alignment=16)
        xv = words(b, qkv_value)
        pos_shifted = arith.shli(b, pos, 8, int64)
        ca_base = arith.addi(b, pos_shifted, lane16, int64)
        ca = b.gep(CS, ca_base)

        out_vec = rotate_bf16x8(b, xv, ca)
        lane_ptr = sh(lane, 16, OFF_ROPE)
        store_aligned_shared(b, out_vec, lane_ptr, v4)
    warp_eq_1 = arith.cmpi(b, ICmp.EQ, warp, 1, int32)
    lane_ult_8 = arith.cmpi(b, ICmp.ULT, lane, 8, int32)
    b.if_(arith.andi(b, warp_eq_1, lane_ult_8, int1), rope)
    nvvm.barrier(b)
    # ---- all threads: quantize the normed 512 (as gen_kquant_kernel), warp g = group g; warp 0 also copies the rope bytes

    def compute_e():
        thread_id_ptr = sh(thread_x, 8, OFF_NORM)
        thread_id_value = load_aligned_shared(b, thread_id_ptr, int32x2)
        return words(b, thread_id_value, 2)

    e = [h for w_ in compute_e() for h in bf16_halves(b, w_)]
    value_i32, ys = quantize_nope_word(b, e)
    thread_id_ptr = sh(thread_x, 4, OFF_NP)
    store_aligned_shared(b, value_i32, thread_id_ptr, int32)

    def emit_sts():
        warp_ptr = sh(warp, 4, OFF_NP + D)
        return store_aligned_shared(b, ys, warp_ptr, float32)

    b.if_(arith.cmpi(b, ICmp.EQ, lane, 0, int32), emit_sts)

    def emit_sts():
        thread_id_ptr = sh(thread_x, 4, OFF_ROPE)
        thread_id_value = load_aligned_shared(b, thread_id_ptr, int32)
        thread_id_ptr_2 = sh(thread_x, 4, OFF_RP)
        return store_aligned_shared(b, thread_id_value, thread_id_ptr_2, int32)

    b.if_(norm_warp, emit_sts)
    nvvm.barrier(b)
    # ---- threads 0..40: the 41 16-byte vectors of the row (0..31 nope, 32 the scales, 33..40 rope)
    src = sh(thread_x, 16, OFF_NP)
    vector_ = arith.cmpi(b, ICmp.ULT, thread_x, 41, int32)
    if parts:
        nope = arith.cmpi(b, ICmp.ULT, thread_x, 33, int32)
        offset = arith.select(b, nope, thread_x, arith.subi(b, thread_x, 33, int32), int32)
        row = arith.select(b, nope, at(OUT0, block_x, NOPE_BYTES), at(OUT1, block_x, ROPE_BYTES), GLOBAL_PTR)
        dst = at(row, offset, 16)
        active = vector_
    else:
        dst = at(at(OUT0, loc, KVS), thread_x, 16)
        loc_ne_0 = arith.cmpi(b, ICmp.NE, loc, 0, int64)
        active = arith.andi(b, loc_ne_0, vector_, int1)

    def emit_st():
        src_value = load_aligned_shared(b, src, v4)
        return b.st(src_value, dst, v4, alignment=16)
    b.if_(active, emit_st)


def emit_query_rope(plan):
    """Read the strided latent key and query suffixes, write packed rotary outputs."""
    b = KernelBuilder([GLOBAL_PTR] * 6)
    query, latent, cache, positions, qr, kr = b.args
    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)
    _rotate_heads(b, query, cache, positions, qr, latent, kr, 2 * plan.problem.KS)
    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)
    return "mla_query_rope", b.func("mla_query_rope", max_threads=plan.block[0])


def _rotate_heads(b, query, cache, positions, qr, latent=None, kr=None, key_stride=None):
    token, tid = b.read_block_x(), b.read_thread_x()
    pos = b.ld(b.gep(positions, arith.muli(b, token, 8, int32), int32), int64, alignment=8)
    lane = arith.andi(b, tid, 7, int32)
    chunk = arith.muli(b, lane, 16, int32)
    head = arith.shrui(b, tid, 3, int32)
    row = b.gep(cache, arith.muli(b, pos, 256, int64))
    coeff = b.gep(row, chunk, int32)

    def rotate(src, stride, head_bytes, dst, output_stride):
        offset = arith.addi(b, arith.muli(b, token, stride, int32), arith.muli(b, head, head_bytes, int32), int32)
        ptr = b.gep(src, arith.addi(b, offset, chunk, int32), int32)
        data = words(b, b.ld(ptr, int32x4, alignment=16))
        target = arith.addi(b, arith.muli(b, token, output_stride, int32), arith.muli(b, tid, 16, int32), int32)
        b.st(rotate_bf16x8(b, data, coeff), b.gep(dst, target, int32), int32x4, alignment=16)

    rotate(query, 8192, 512, qr, 2048)
    if latent is not None:
        b.if_(arith.cmpi(b, ICmp.ULT, tid, 8, int32), lambda: rotate(latent, key_stride, 0, kr, 128))
