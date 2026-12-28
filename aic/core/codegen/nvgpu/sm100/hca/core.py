from aic.core.codegen.dtypes import (
    GLOBAL_PTR, SHARED_PTR, float32, float32x2, float32x4, int1, int32, int32x4, int64, int8,
)
from aic.core.codegen.nvgpu.common.intrinsics import bf16x2, fma_f32x2
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.packing import bf16_halves, words
from aic.core.dialects import arith, llvm, math, nvvm, vector
from aic.core.dialects.arith import ICmp
from aic.core.codegen.nvgpu.sm100.hca.combine import late, combine_stage
from ..attention import BT, H, D, ROPE, NOPE, byte_offset_fn, lanes, bfly, tree, dequant_fp8, free_tmem, AttnTile
from ..tcgen05_gemm_ops import tile_base


def _v4_scale(b, e, packed):
    """UE8M0 zero denotes 2^-127. Packed loads use unsigned max."""
    if packed:
        bits = arith.maxui(b, arith.shli(b, e, 23, int32), b.i32(0x400000), int32)
    else:
        zero = arith.cmpi(b, ICmp.EQ, e, 0, int32)
        bits = arith.select(b, zero, b.i32(0x400000), arith.shli(b, e, 23, int32), int32)
    return arith.bitcast(b, bits, int32, float32)


HCA = AttnTile(D // 64)
OFF_B = HCA.B
OFF_VALID = HCA.VALID
SMEM_PARTIAL = HCA.SMEM


def qprep(b, Q, FR, thread_id, eps=1e-6, *, serial=False):
    """Q: the token's [16, 512] bf16, FR: its rope row ([64] f32: cos, sin per pair). Returns the 32 bf16x2 words of the thread (rep r: words 4 r .. 4 r + 3) and the
    byte offset (i64) of its first chunk in a [16, 512] bf16 matrix (rep r at + 128 r)."""
    f = b.f32
    wide = byte_offset_fn(b)
    wid = arith.shrui(b, thread_id, 5, int32)
    lane = arith.andi(b, thread_id, 31, int32)
    jg = arith.andi(b, lane, 7, int32)
    wid_offset = arith.muli(b, wid, 4, int32)
    lane_high = arith.shrui(b, lane, 3, int32)
    row_at_base = arith.addi(b, wid_offset, lane_high, int32)
    wid_i64 = wide(row_at_base, D * 2)
    jg_i64 = wide(jg, 16)
    row_at = arith.addi(b, wid_i64, jg_i64, int64)
    qa = b.gep(Q, row_at)

    def load_row_words(r):
        qa_value = b.ld(qa, int32x4, offset=128 * r, alignment=16)
        return words(b, qa_value)

    def unpack_pair(w):
        w_halves = bf16_halves(b, w)
        return vector.from_elements(b, list(w_halves), float32x2)

    vec = [unpack_pair(w) for r in range(8) for w in load_row_words(r)]
    mul = lambda x, y: arith.mulf(b, x, y, float32x2)
    fma = lambda x, y, z: fma_f32x2(b, x, y, z)

    def pair_square_sum(k):
        vec_product = mul(vec[2 * k + 1], vec[2 * k + 1])
        return fma(vec[2 * k], vec[2 * k], vec_product)

    if serial:
        # The low lane of Gluon 3.7.1's packed reduction accumulates
        # consecutive scalar squares before the warp shuffle.
        ss = f(0.0)
        for pair in vec:
            for v in lanes(b, pair):
                ss = math.fma(b, v, v, ss, float32)
    else:
        ss_tree = tree(b, [pair_square_sum(k) for k in range(16)])
        ss_lanes = lanes(b, ss_tree)
        ss = arith.addf(b, *ss_lanes, float32)
    for d in (4, 2, 1):
        ss_bfly = bfly(b, ss, d)
        ss = arith.addf(b, ss, ss_bfly, float32)
    rinv_const = f(1.0)
    ss_acc = math.fma(b, ss, f(1.0 / D), f(eps), float32)
    ss_sqrt_approx = nvvm.sqrt_approx(b, ss_acc, float32, ftz=True)
    rinv = nvvm.divf(b, rinv_const, ss_sqrt_approx, float32, full=True)
    rv = vector.from_elements(b, [rinv, rinv], float32x2)
    one = vector.from_elements(b, [f(1.0), f(1.0)], float32x2)
    zero = vector.from_elements(b, [f(0.0), f(0.0)], float32x2)
    out = []
    for k in range(28):
        t = mul(rv, vec[k])
        t_times_one = mul(t, one)
        t_acc = fma(t, zero, t_times_one)
        t_lanes = lanes(b, t_acc)
        out.append(bf16x2(b, *reversed(t_lanes)))
    jg_i64 = wide(jg, 32)
    fa = b.gep(FR, jg_i64)

    def compute_c(h, k):
        fa_value = b.ld(fa, float32x4, offset=16 * h, alignment=16)
        return vector.extract(b, fa_value, [k], float32x4, float32)

    cs = [compute_c(h, k) for h in range(2) for k in range(4)]
    for m in range(4):
        c = cs[2 * m]
        s = cs[2 * m + 1]
        rv_times_vec = mul(rv, vec[28 + m])
        t0, t1 = lanes(b, rv_times_vec)
        t1_times_s = arith.mulf(b, t1, s, float32)
        t1_neg = arith.negf(b, t1_times_s, float32)
        lo = math.fma(b, t0, c, t1_neg, float32)
        t0_times_s = arith.mulf(b, t0, s, float32)
        hi = math.fma(b, t1, c, t0_times_s, float32)
        out.append(bf16x2(b, hi, lo))
    return out, row_at


def _v4_addresses(b, cfg, cache, ids, mask, shift, page, scale_off, nope_at, rope_at):
    """Use the padded page stride for addressing, but the logical page size for scales."""
    wide = byte_offset_fn(b)
    slot = arith.andi(b, ids, mask, int32)
    ids_high = arith.shrui(b, ids, shift, int32)
    ids_i64 = wide(ids_high)
    page_i64 = wide(page)
    page_offset = arith.muli(b, ids_i64, page_i64, int64)
    pa = b.gep(cache, page_offset)
    row = arith.muli(b, slot, cfg["KV_ROW"], int32)
    nope_base = arith.addi(b, row, nope_at, int32)
    row_i64 = wide(nope_base)
    nope = b.gep(pa, row_i64)
    slot_offset = arith.muli(b, slot, cfg["KV_SROW"], int32)
    scales_base = arith.addi(b, slot_offset, scale_off, int32)
    slot_i64 = wide(scales_base)
    scales = b.gep(pa, slot_i64)
    row_index = arith.addi(b, row, rope_at, int32)
    row_i64 = wide(row_index)
    pa_ptr = b.gep(pa, row_i64)
    return nope, scales, pa_ptr


def partial_tile(b, args, token_id, tile_id, thread_id, base, cfg, *, standalone_late=False):
    """Tile tile_id of token token_id (i32 values) by the 128 threads thread_id, then the tensor memory freed. args KV, E, IDX, EI, L, EL, Q, FR, POS, PART, MAX, SUM; base: the
    1024-aligned shared memory. cfg: NT, KT, NK, NE, IS, EIS, KP, EP, KP_SHIFT, EP_SHIFT, KS, ES, KP_SCALE_OFF, EP_SCALE_OFF, KV_ROW, KV_SROW, KTOKENS, ETOKENS,
    SCALE, QS."""
    KV, E, IDX, EI, L, EL, Q, FR, POS, PART, MAX, SUM = args[:12]
    NT = cfg["NT"]
    pipeline = cfg.get("PIPELINE_FIRST", False)
    packed = standalone_late or pipeline
    KT = cfg["KT"]
    i32 = b.i32
    wide = byte_offset_fn(b)

    def at(pointer, index, n):
        index_i64 = wide(index, n)
        return b.gep(pointer, index_i64)

    sh = lambda offset: b.gep(base, offset, int32, pointer_type=SHARED_PTR)

    def sts(value, offset, ty=int32x4):
        offset_ptr = sh(offset)
        return b.st(value, offset_ptr, ty, alignment=16 if ty in (int32x4, float32x4) else None, pointer_type=SHARED_PTR)

    # the tile's parameters: window tiles t < KT, compressed tiles after
    swa = arith.cmpi(b, ICmp.ULT, tile_id, KT, int32)
    pick = lambda x, y, ty=int32: arith.select(b, swa, x, y, ty)
    tile_id_minus_kt = arith.subi(b, tile_id, KT, int32)
    at0 = arith.muli(b, pick(tile_id, tile_id_minus_kt), BT, int32)
    ids_at = pick(IDX, EI, GLOBAL_PTR)
    length_at = pick(L, EL, GLOBAL_PTR)
    cache = pick(KV, E, GLOBAL_PTR)
    stride = pick(i32(cfg["IS"]), i32(cfg["EIS"]))
    count = pick(i32(cfg["NK"]), i32(cfg["NE"]))
    tokens = pick(i32(cfg["KTOKENS"]), i32(cfg["ETOKENS"]))
    shift = pick(i32(cfg["KP_SHIFT"]), i32(cfg["EP_SHIFT"]))
    page = pick(i32(cfg["KS"]), i32(cfg["ES"]))
    scale_off = pick(i32(cfg["KP_SCALE_OFF"]), i32(cfg["EP_SCALE_OFF"]))
    mask = pick(i32(cfg["KP"] - 1), i32(cfg["EP"] - 1))
    length_at_at = at(length_at, token_id, 4)
    length = b.ld(length_at_at, int32, alignment=4)
    # prefetch this token's q (16 x 512 bf16, 16 KB: 128 bytes per thread) and its rope row into L2: their loads come after the KV tile and would otherwise be a
    # second DRAM round trip after the index -> KV one
    qa = at(Q, token_id, cfg["QS"] * 2)
    pos_at = at(POS, token_id, 8)
    pos_value = b.ld(pos_at, int64, alignment=8)
    pos_offset = arith.muli(b, pos_value, ROPE * 4, int64)
    fr = b.gep(FR, pos_offset)
    thread_id_i64 = wide(thread_id, 128)
    qa_ptr = b.gep(qa, thread_id_i64)
    nvvm.prefetch(b, qa_ptr, GLOBAL_PTR, level=nvvm.PrefetchCacheLevel.L2)

    def prefetch_frequencies():
        for offset in (0, 128):
            nvvm.prefetch(b, b.gep(fr, offset), GLOBAL_PTR, level=nvvm.PrefetchCacheLevel.L2)

    b.if_(arith.cmpi(b, ICmp.EQ, thread_id, 0, int32), prefetch_frequencies)
    # the KV tile -> swizzled shared memory. Thread (warp w, lane l) holds rows r0 + 16 i (r0 = 4 w + l / 8, i = 0..3) and the 16 byte chunk l % 8 of each of the
    # 8 atoms j (columns 64 j + 8 (l % 8) .. +7): atoms 0..6 are nope (8 fp8 and one ue8m0 scale byte per chunk), atom 7 is rope (8 bf16), the layout of Gluon's partial
    wid = arith.shrui(b, thread_id, 5, int32)
    lane = arith.andi(b, thread_id, 31, int32)
    wid_offset = arith.muli(b, wid, 4, int32)
    lane_high = arith.shrui(b, lane, 3, int32)
    r0 = arith.addi(b, wid_offset, lane_high, int32)
    chunk = arith.andi(b, lane, 7, int32)
    count_minsi = arith.minsi(b, count, length, int32)
    at0_delta = arith.subi(b, count_minsi, at0, int32)
    lim = arith.subi(b, at0_delta, r0, int32)
    token_id_offset = arith.muli(b, token_id, stride, int32)
    ia0_base = arith.addi(b, token_id_offset, at0, int32)
    ia0_base_2 = arith.addi(b, ia0_base, r0, int32)
    ia0 = at(ids_at, ia0_base_2, 4)
    r0_offset = arith.muli(b, r0, 128, int32)
    r0_masked = arith.andi(b, r0, 7, int32)
    chunk_xor = arith.xori(b, r0_masked, chunk, int32)
    r0_scaled = arith.shli(b, chunk_xor, 4, int32)
    swizzled = arith.addi(b, r0_offset, r0_scaled, int32)      # the chunk goes to chunk ^ (row & 7)
    first = arith.cmpi(b, ICmp.EQ, chunk, 0, int32)
    chunk_scaled_2 = arith.shli(b, chunk, 3, int32)
    chunk_scaled = arith.shli(b, chunk, 4, int32)
    nope_at = chunk_scaled_2
    rope_at = arith.addi(b, chunk_scaled, NOPE, int32)
    # Standalone tiles have a dedicated region. Reserve tensor memory
    # while fetching K/V and use sync_tmem's barrier for both operands.
    standalone = cfg.get("STANDALONE", False)

    def compute():
        if standalone:
            HCA.setup(b, base, thread_id)
        stores = []
        for i in range(4):
            live = arith.cmpi(b, ICmp.SGT, lim, 16 * i, int32)
            ia0_ptr = b.gep(ia0, 64 * i)
            ids = b.ld_if(live, ia0_ptr, default=i32(-1))
            ids_ult_tokens = arith.cmpi(b, ICmp.ULT, ids, tokens, int32)
            ok = arith.andi(b, live, ids_ult_tokens, int1)
            nope, scales, pa_ptr = _v4_addresses(b, cfg, cache, ids, mask, shift, page,
                                                 scale_off, nope_at, rope_at)
            stores.append((64 * 128 * 7 + 2048 * i, b.ld_if(ok, pa_ptr, count=4)))
            # V4 stores seven UE8M0 exponents plus padding in an aligned row.
            if packed:
                scale_words = b.ld_if(ok, scales, count=2)
            for j in range(7):
                nope_ptr = b.gep(nope, 64 * j)
                pair = b.ld_if(ok, nope_ptr, count=2)
                if packed:
                    shifted = arith.shrui(b, scale_words[j // 4], 8 * (j % 4), int32)
                    e = arith.andi(b, shifted, 255, int32)
                else:
                    e = b.ld_if(ok, b.gep(scales, j), int8)
                scale = _v4_scale(b, e, packed)
                stores.append((64 * 128 * j + 2048 * i, [w for word in pair for w in dequant_fp8(b, word, scale)]))

            def emit_sts(ok=ok, i=i):
                ok_i8 = arith.cast(b, ok, int8)
                r0_index = arith.addi(b, r0, OFF_VALID + 16 * i, int32)
                return sts(ok_i8, r0_index, int8)

            b.if_(first, emit_sts)
        # q' = rope(rms(q)) of this token into the B atoms (q and its rope row were prefetched into L2 before the KV tile)
        def prepare_query():
            return qprep(b, qa, fr, thread_id, serial=cfg.get("SERIAL_Q", False))[0]

        if standalone:
            q = prepare_query()
        for offset, ws in stores:
            ws_vec = vector.from_elements(b, ws, int32x4)
            swizzled_index = arith.addi(b, swizzled, offset, int32)
            sts(ws_vec, swizzled_index)
        if not standalone:
            q = prepare_query()
        for r in range(8):
            q_vec = vector.from_elements(b, q[4 * r:4 * r + 4], int32x4)
            swizzled_index = arith.addi(b, swizzled, OFF_B + r * H * 128, int32)
            sts(q_vec, swizzled_index)
        nvvm.fence_proxy(b, nvvm.ProxyKind.ASYNC_SHARED, space=nvvm.SharedSpace.SHARED_CTA)
        if not standalone:
            nvvm.barrier(b)
            HCA.setup(b, base, thread_id)
        tmem = HCA.sync_tmem(b, base)
        token_id_offset = arith.muli(b, token_id, NT, int32)
        HCA.attend(b, base, thread_id, tmem, arith.addi(b, token_id_offset, tile_id, int32), cfg["SCALE"], (PART, MAX, SUM),
                   early_stats=packed)
        free_tmem(b, thread_id, tmem, 128)

    # Overlap the late decision with query prefetch. No cache payload is
    # accessed until we know this CTA owns its tile.
    if pipeline:
        _unless_late(b, args, token_id, tile_id, cfg, cfg, compute)
    else:
        compute()


def last_tile(b, el, KT):
    """the tile of a late token's last compressed entry: KT + (max(el, 1) - 1) / 64"""
    el_maxsi = arith.maxsi(b, el, 1, int32)
    el_delta = arith.subi(b, el_maxsi, 1, int32)
    el_high = arith.shrsi(b, el_delta, 6, int32)
    return arith.addi(b, el_high, KT, int32)


def _unless_late(b, pargs, token_id, tile_id, pcfg, ccfg, run):
    wide = byte_offset_fn(b)
    token_id_i64 = wide(token_id, 4)
    pargs_ptr = b.gep(pargs[5], token_id_i64)
    el = b.ld(pargs_ptr, int32, alignment=4)
    tile_id_eq_limit = arith.cmpi(b, ICmp.EQ, tile_id, last_tile(b, el, pcfg["KT"]), int32)
    skip = arith.andi(b, tile_id_eq_limit, late(b, el, pargs[8], token_id, ccfg), int1)
    b.if_(arith.xori(b, skip, b.const(1, int1), int1), run)


def first_tile(b, pargs, token_id, tile_id, thread_x, base, pcfg, ccfg):
    def run():
        partial_tile(b, pargs, token_id, tile_id, thread_x, base, pcfg)

    if ccfg is not None and not pcfg.get("PIPELINE_FIRST"):
        _unless_late(b, pargs, token_id, tile_id, pcfg, ccfg, run)
    else:
        run()


def gen_partial_kernel(cfg, name="hca_partial"):
    """One block per token and tile, with no combine or communication."""
    b = KernelBuilder([GLOBAL_PTR] * 12)
    if cfg.get("PIPELINE_FIRST"):
        nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)
        nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)
    base = tile_base(b, SMEM_PARTIAL)
    first_tile(b, b.args, b.read_block_x(), b.read_block_y(), b.read_thread_x(), base, cfg,
               cfg if cfg.get("TILE1") else None)
    return name, b.func(name, max_threads=128)


def gen_late_tile(cfg, name="hca_partial_tile2"):
    """Publish the last compressed tile on the side stream."""
    b = KernelBuilder([GLOBAL_PTR] * 13)
    args = b.args
    wide = byte_offset_fn(b)
    thread_x = b.read_thread_x()
    leader = arith.cmpi(b, ICmp.EQ, thread_x, 0, int32)
    base = tile_base(b, SMEM_PARTIAL)
    SYNC = args[12]
    # Only positions and extra lengths are guaranteed stable before PDL
    # completion on the explicit ready path. Inactive CTAs touch nothing else.
    early = cfg.get("READY_LATE", False)
    if not early:
        nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)
    block_x = b.read_block_x()
    token_id_i64 = wide(block_x, 4)
    args_ptr = b.gep(args[5], token_id_i64)
    el = b.ld(args_ptr, int32, alignment=4)

    def run():
        if early:
            nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)

        def sequence():
            ptr = b.gep(SYNC, 8)
            word = b.ld(ptr, int64, alignment=8, volatile=True)
            return arith.cast(b, arith.shrsi(b, word, 20, int64), int32)

        # Independent mode has a stable sequence until the stream completes.
        epoch = sequence() if cfg.get("STANDALONE") else None
        partial_tile(b, args, block_x, last_tile(b, el, cfg["KT"]), thread_x, base, cfg,
                     standalone_late=epoch is not None)
        nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)
        def signal():
            seq = sequence() if epoch is None else epoch
            token_id_i64 = wide(block_x, 4)
            token_id_plus_32 = arith.addi(b, token_id_i64, 32, int64)
            sync_ptr = b.gep(SYNC, token_id_plus_32)
            seq_plus_1 = arith.addi(b, seq, 1, int32)
            llvm.atomicrmw(b, llvm.AtomicBinOp.XCHG, sync_ptr, seq_plus_1, llvm.AtomicOrdering.RELEASE, int32, GLOBAL_PTR,
                           syncscope=llvm.SyncScope.DEVICE)
        b.if_(leader, signal)
    b.if_(late(b, el, args[8], block_x, cfg), run)
    return name, b.func(name, max_threads=128)


def _publish_grid(b, leader, epoch, blocks):
    """Release one ticket per CTA and acquire the complete grid epoch."""
    def arrive():
        ticket = llvm.atomicrmw(b, llvm.AtomicBinOp.ADD, epoch, b.i64(1), llvm.AtomicOrdering.RELEASE, int64, GLOBAL_PTR,
                                syncscope=llvm.SyncScope.DEVICE)
        ticket_mod_blocks = arith.remui(b, ticket, blocks, int64)
        ticket_delta = arith.subi(b, ticket, ticket_mod_blocks, int64)
        target = arith.addi(b, ticket_delta, blocks, int64)

        def compute_value():
            gb_value = b.ld(epoch, int64, alignment=8,
                            ordering=llvm.AtomicOrdering.ACQUIRE, syncscope=llvm.SyncScope.DEVICE)
            return (arith.cmpi(b, ICmp.ULT, gb_value, target, int64),)

        b.while_(compute_value, lambda: ())
    b.if_(leader, arrive)
    nvvm.barrier(b)


def gen_core_kernel(pcfg, ccfg, name="hca_core", *, late_skip=False):
    """Partial tiles publish their results before the TP4 combine phase."""
    if late_skip != ("MIX_PLAN" in ccfg):
        raise ValueError("late HCA core requires the embedded postmix plan")
    ptrs = 27 if late_skip else 24
    b = KernelBuilder([GLOBAL_PTR] * ptrs + [int64] * 2)
    a = b.args
    pargs = a[:12]
    epoch = a[23]
    NT = pcfg["NT"]
    nprog = ccfg["NPROG"]
    i32 = b.i32
    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)
    thread_x = b.read_thread_x()
    block_x = b.read_block_x()
    leader = arith.cmpi(b, ICmp.EQ, thread_x, 0, int32)
    base = tile_base(b, SMEM_PARTIAL)

    def tile():
        token_id = arith.divui(b, block_x, NT, int32)
        token_id_offset = arith.muli(b, token_id, NT, int32)
        tile_id = arith.subi(b, block_x, token_id_offset, int32)
        first_tile(b, pargs, token_id, tile_id, thread_x, base, pcfg, ccfg if late_skip else None)

    b.if_(arith.cmpi(b, ICmp.ULT, block_x, i32(ccfg["T"] * NT), int32), tile)
    nvvm.barrier(b)

    _publish_grid(b, leader, epoch, nprog)
    combine_stage(b, [a[9], a[10], a[11], *a[12:23], a[-2], a[-1]], ccfg,
                  wait=False, all_tiles_ready=not late_skip)
    if late_skip:
        from aic.core.codegen.nvgpu.sm100.hca.postmix import postmix_stage

        nvvm.barrier(b)
        _publish_grid(b, leader, epoch, nprog)
        postmix_stage(b, a[13], a[24], a[7], a[8], a[25], a[26], b.smem_ptr(SMEM_PARTIAL),
                      plan=ccfg["MIX_PLAN"], embedded=True)
    return name, b.func(name, max_threads=128)
