from aic.core.codegen.dtypes import GLOBAL_PTR, float32, float32x2, int1, int32, int32x4, int64, int64x2
from aic.core.codegen.nvgpu.common.intrinsics import bf16x2, fma_f32x2
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.dialects import arith, llvm, math, nvvm, vector
from aic.core.dialects.arith import FCmp, ICmp
from ..attention import LOG2E, NEG_INF, INF, byte_offset_fn, lanes, bfly, tree
from ..communication.push import PushPlane


def late(b, el, POS, token, cfg):
    """the token's last tile is written by the TILE_MODE 2 partial: pos + 1 - el * C_RATIO <= token % TPR (i1)"""
    wide = byte_offset_fn(b)
    token_i64 = wide(token, 8)
    pos_ptr = b.gep(POS, token_i64)
    pos = b.ld(pos_ptr, int64, alignment=8)
    pos_plus_1 = arith.addi(b, pos, 1, int64)
    el_i64 = arith.extsi(b, el, int32, int64)
    el_offset = arith.muli(b, el_i64, b.i64(cfg["C_RATIO"]), int64)
    first = arith.subi(b, pos_plus_1, el_offset, int64)
    token_mod_cfg = arith.remui(b, token, cfg["TPR"], int32)
    token_i64 = wide(token_mod_cfg)
    return arith.cmpi(b, ICmp.SLE, first, token_i64, int64)


def _relaxed_pair(b, pointer):
    """ld.relaxed.sys of the two 8 byte atoms at pointer"""
    return b.load_relaxed_sys(pointer, bits=64)


def combine_stage(b, args, cfg, wait=True, *, all_tiles_ready=False):
    """args PART, MAX, SUM, SINK, OUT, P0..P{W-1}, RECV, COUNTER, SYNC, EL, POS, RANK, SLOT; grid NPROG CTAs of 128 threads. wait: griddepcontrol.wait first
    (the stand-alone kernel, launched with PDL). A late token's rows wait for its SYNC flag; at the end thread 0 of each CTA adds to SYNC64[1] (CTA 0 also moves it to the
    next epoch of 2^20)."""
    NT = cfg["NT"]
    T = cfg["T"]
    NL = cfg["NL"]
    Dc = cfg["D"]
    W = cfg["W"]
    NPROG = cfg["NPROG"]
    assert (NL, Dc, W) == (16, 512, 4) and NT <= 32
    PART, MAX, SUM, SINK, OUT, *rest = args
    workspaces = rest[:W]
    (RECV, COUNTER, SYNC, EL, POS, RANK, SLOT) = rest[W:]
    ROWV = NL * Dc // 8
    i32 = b.i32
    i64 = b.i64
    f = b.f32
    wide = byte_offset_fn(b)

    def at(pointer, index, n):
        index_i64 = wide(index, n)
        return b.gep(pointer, index_i64)

    vec2 = lambda x, y: vector.from_elements(b, [x, y], float32x2)
    block_x = b.read_block_x()
    grid_size_x = b.read_grid_size_x()
    if wait:
        nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)
    plane = PushPlane(b, workspaces, RECV, COUNTER, SLOT)
    thread_id = plane.thread_x
    rank_offset = arith.muli(b, RANK, SLOT, int64)
    send = arith.addi(b, rank_offset, plane.phase, int64)

    def epoch_seq():
        sync_ptr = b.gep(SYNC, 8)
        sync_value = b.ld(sync_ptr, int64, alignment=8, volatile=True)
        sync_high = arith.shrsi(b, sync_value, 20, int64)
        return arith.cast(b, sync_high, int32)

    def item_body(item):
        token = arith.shrui(b, item, 4, int32)
        h = arith.andi(b, item, 15, int32)

        def wait_late():            # until its last tile is written
            want = arith.addi(b, epoch_seq(), 1, int32)
            token_i64 = wide(token, 4)
            token_plus_32 = arith.addi(b, token_i64, 32, int64)
            flag = b.gep(SYNC, token_plus_32)

            def compute_value():
                flag_value = b.ld(flag, int32, alignment=4,
                                  ordering=llvm.AtomicOrdering.ACQUIRE, syncscope=llvm.SyncScope.DEVICE)
                return (arith.cmpi(b, ICmp.NE, flag_value, want, int32),)

            b.while_(compute_value, lambda: ())
        if not all_tiles_ready:
            el_at = at(EL, token, 4)
            el_value = b.ld(el_at, int32, alignment=4)
            b.if_(late(b, el_value, POS, token, cfg), wait_late)
        # the stats of the NT tiles (written by other CTAs: L2 only)
        token_offset = arith.muli(b, token, NT * NL, int32)
        stat0 = arith.addi(b, token_offset, h, int32)
        den = []
        mxr = []
        for t in range(NT):
            stat0_index = arith.addi(b, stat0, t * NL, int32)
            sum_at = at(SUM, stat0_index, 4)
            den.append(b.ld_if(None, sum_at, float32, cache=nvvm.LoadCacheModifierKind.CG))
            stat0_index = arith.addi(b, stat0, t * NL, int32)
            max_at = at(MAX, stat0_index, 4)
            mxr.append(b.ld_if(None, max_at, float32, cache=nvvm.LoadCacheModifierKind.CG))
        sink_at = at(SINK, h, 4)
        sink = b.ld(sink_at, float32, alignment=4)
        some = [arith.cmpf(b, FCmp.OGT, d, f(0.0), float32) for d in den]
        mxm = [arith.select(b, some[t], mxr[t], f(NEG_INF), float32) for t in range(NT)]
        m = sink
        for x in mxm:
            m = arith.maxnumf(b, m, x, float32)
        m_abs = math.absf(b, m, float32)
        m_oeq_inf = arith.cmpf(b, FCmp.OEQ, m_abs, f(INF), float32)
        m = arith.select(b, m_oeq_inf, f(0.0), m, float32)

        def e(x):
            x_minus_m = arith.subf(b, x, m, float32)
            log2e_product = arith.mulf(b, x_minus_m, f(LOG2E), float32)
            return nvvm.ex2(b, log2e_product, float32)

        ex = [e(x) for x in mxm] + [f(0.0)] * (32 - NT)
        dd = den + [f(0.0)] * (32 - NT)
        # The 3.7.1 Gluon compiler contracts the 18-tile reduction in
        # serial order. The checked-in Gluon PTX uses a packed binary tree.
        serial = cfg["PLAN"].serial
        if serial:
            denom_sum = arith.mulf(b, ex[1], dd[1], float32)
            for t in [0, *range(2, NT)]:
                denom_sum = math.fma(b, ex[t], dd[t], denom_sum, float32)
        else:
            E = [vec2(ex[2 * j], ex[2 * j + 1]) for j in range(16)]
            Dv = [vec2(dd[2 * j], dd[2 * j + 1]) for j in range(16)]

            def pair_dot_product(k):
                e_times_dv = arith.mulf(b, E[2 * k + 1], Dv[2 * k + 1], float32x2)
                return fma_f32x2(b, E[2 * k], Dv[2 * k], e_times_dv)

            s = tree(b, [pair_dot_product(k) for k in range(8)])
            denom_lanes = lanes(b, s)
            denom_sum = arith.addf(b, *denom_lanes, float32)
        sink_e = e(sink)
        denom = arith.addf(b, sink_e, denom_sum, float32)
        inv = nvvm.divf(b, f(1.0), denom, float32, full=True)
        denom_ogt_limit = arith.cmpf(b, FCmp.OGT, denom, f(0.0), float32)
        inv = arith.select(b, denom_ogt_limit, inv, f(0.0), float32)
        sink_une_inf = arith.cmpf(b, FCmp.UNE, sink, f(INF), float32)
        inv = arith.select(b, sink_une_inf, inv, f(0.0), float32)
        # the weighted rows: thread thread_id holds columns 4 thread_id .. 4 thread_id + 3
        part_at = at(PART, stat0, Dc * 4)
        thread_id_i64 = wide(thread_id, 16)
        part = b.gep(part_at, thread_id_i64)
        chunks = []
        for c in range((NT + 7) // 8):
            rows = []
            for t in range(8 * c, 8 * c + 8):
                if t < NT:
                    factor = arith.select(b, some[t], e(mxr[t]), f(0.0), float32)

                    def compute_pr():
                        part_ptr = b.gep(part, t * NL * Dc * 4)
                        return b.ld_if(None, part_ptr, float32, count=4, cache=nvvm.LoadCacheModifierKind.CG)

                    rows.append((factor, compute_pr()))
                else:
                    rows.append((f(0.0), [f(0.0)] * 4))

            def reduce_column(k):
                products = [arith.mulf(b, weight, values[k], float32) for weight, values in rows]
                acc = products[1]
                for j in (0, 2, 3, 4, 5, 6, 7):
                    # Gluon packs the first column's products in pairs
                    # across tiles 2..7, so those adds do not contract.
                    if c == 0 and k == 0 and j >= 2:
                        acc = arith.addf(b, acc, products[j], float32)
                    else:
                        acc = math.fma(b, rows[j][0], rows[j][1][k], acc, float32)
                return acc

            if serial:
                chunks.append([vec2(reduce_column(k), reduce_column(k + 1)) for k in (0, 2)])
            else:
                products = [[arith.mulf(b, weight, v, float32) for v in values] for weight, values in rows]
                chunks.append([tree(b, [vec2(r[k], r[k+1]) for r in products]) for k in (0, 2)])
        cols = []
        for which in (0, 1):
            for k in (0, 1):
                acc = f(0.0)
                for c in range((NT + 7) // 8):
                    chunks_lanes = lanes(b, chunks[c][which])
                    acc = arith.addf(b, acc, chunks_lanes[k], float32)
                cols.append(arith.mulf(b, inv, acc, float32))
        # the 8 byte atom of 4 bf16: 0 is the "not arrived" marker, it is sent as 0x8000 (the library's bf16 -0.0); even threads push their atom and the odd neighbour's
        w0 = bf16x2(b, cols[1], cols[0])
        w1 = bf16x2(b, cols[3], cols[2])
        w0_bits = arith.ori(b, w0, w1, int32)
        w0_eq_0 = arith.cmpi(b, ICmp.EQ, w0_bits, 0, int32)
        w0 = arith.select(b, w0_eq_0, i32(0x8000), w0, int32)
        q0 = bfly(b, w0, 1, int32)
        q1 = bfly(b, w1, 1, int32)
        item_i64 = wide(item, Dc * 2)
        thread_id_high = arith.shrui(b, thread_id, 1, int32)
        thread_id_i64 = wide(thread_id_high, 16)
        offset_base = arith.addi(b, item_i64, thread_id_i64, int64)
        offset = arith.addi(b, send, offset_base, int64)

        def push():
            packed_vec = vector.from_elements(b, [w0, w1, q0, q1], int32x4)
            packed = llvm.bitcast(b, packed_vec, int32x4, int64x2)
            atoms = [vector.extract(b, packed, [i], int64x2, int64) for i in range(2)]
            for ws in workspaces:
                ws_ptr = b.gep(ws, offset)
                b.store_relaxed_sys(ws_ptr, atoms, bits=64)
        thread_id_masked = arith.andi(b, thread_id, 1, int32)
        b.if_(arith.cmpi(b, ICmp.EQ, thread_id_masked, 0, int32), push)
        return (arith.addi(b, item, grid_size_x, int32),)
    if cfg["PLAN"].one_row:
        def once():
            item_body(block_x)
        b.if_(arith.cmpi(b, ICmp.ULT, block_x, T * NL, int32), once)
    else:
        b.while_(lambda item: (arith.cmpi(b, ICmp.ULT, item, T * NL, int32), item), item_body, [(block_x, int32)], [int32])
    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)

    # poll: the thread's vectors of the gathered rows, from each of the W slots of the own workspace: the 4 loads first, then each spins until both atoms arrived
    def poll(vid):
        recv_ptr = b.gep(RECV, plane.phase)
        vid_i64 = wide(vid, 16)
        src = b.gep(recv_ptr, vid_i64)
        tok = arith.shrui(b, vid, ROWV.bit_length() - 1, int32)
        vin = arith.andi(b, vid, ROWV - 1, int32)

        def compute_slot(s):
            slot_offset = arith.muli(b, SLOT, s, int64)
            return b.gep(src, slot_offset)

        slots = [compute_slot(s) for s in range(W)]
        got = [_relaxed_pair(b, a) for a in slots]
        for s in range(W):

            def missing(lo, hi):
                lo_eq_0 = arith.cmpi(b, ICmp.EQ, lo, 0, int64)
                hi_eq_0 = arith.cmpi(b, ICmp.EQ, hi, 0, int64)
                return (arith.ori(b, lo_eq_0, hi_eq_0, int1), lo, hi)

            pair = b.while_(missing, lambda lo, hi, s=s: tuple(_relaxed_pair(b, slots[s])), [(x, int64) for x in got[s]], [int64, int64])
            tok_offset = arith.muli(b, tok, W, int32)
            dst_base = arith.addi(b, tok_offset, s, int32)
            rowv_offset = arith.muli(b, dst_base, ROWV, int32)
            dst_base_2 = arith.addi(b, rowv_offset, vin, int32)
            dst = at(OUT, dst_base_2, 16)
            pair_vec = vector.from_elements(b, list(pair), int64x2)
            b.st(pair_vec, dst, int64x2, alignment=16)
            b.store_relaxed_sys(slots[s], [i64(0), i64(0)], bits=64)
        return (arith.addi(b, vid, plane.stride, int32),)
    if cfg["PLAN"].one_vector:
        def once():
            poll(plane.first)
        b.if_(arith.cmpi(b, ICmp.ULT, plane.first, T * ROWV, int32), once)
    else:
        b.while_(lambda vid: (arith.cmpi(b, ICmp.ULT, vid, T * ROWV, int32), vid), poll, [(plane.first, int32)], [int32])
    plane.finish()
    pid_eq_0 = arith.cmpi(b, ICmp.EQ, block_x, 0, int32)
    step = arith.select(b, pid_eq_0, i64((1 << 20) - NPROG + 1), i64(1), int64)

    def emit_atomicrmw():
        sync_ptr = b.gep(SYNC, 8)
        llvm.atomicrmw(b, llvm.AtomicBinOp.ADD, sync_ptr, step, llvm.AtomicOrdering.MONOTONIC, int64, GLOBAL_PTR,
                       syncscope=llvm.SyncScope.DEVICE)

    b.if_(arith.cmpi(b, ICmp.EQ, thread_id, 0, int32), emit_atomicrmw)


def gen_combine_kernel(cfg, name="hca_combine"):
    b = KernelBuilder([GLOBAL_PTR] * 14 + [int64] * 2)       # PART, MAX, SUM, SINK, OUT, P0..P3, RECV, COUNTER, SYNC, EL, POS, then RANK, SLOT
    combine_stage(b, b.args, cfg)
    return name, b.func(name, max_threads=128)
