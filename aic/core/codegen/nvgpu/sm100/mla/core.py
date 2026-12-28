"""Persistent local MLA with either a work queue or one CTA per partial.
All blocks claim tasks in arrival order before waiting on row counters.
"""
from aic.core.codegen.dtypes import GLOBAL_PTR, SHARED_PTR, float32, int1, int32, int32x4, int64, int8
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.nvgpu.common.memory import byte_offset
from aic.core.codegen.nvgpu.sm100.attention import AttnTile, dequant_fp8
from aic.core.codegen.nvgpu.sm100.mla.combine import combine_rows
from aic.core.codegen.nvgpu.sm100.tcgen05_gemm_ops import tile_base, deallocate_tmem
from aic.core.dialects import arith, llvm, nvvm, vector
from aic.core.dialects.arith import ICmp

BT = 64
H = 16
D = 512
ROPE = 64
LAYOUT = AttnTile(D // 64 + 1)           # 8 nope atoms and the rope atom
ATOMS = LAYOUT.atoms
OFF_B = LAYOUT.B
OFF_VALID = LAYOUT.VALID
OFF_SLOT = LAYOUT.SLOT
SMEM = LAYOUT.SMEM
setup = LAYOUT.setup
sync_tmem = LAYOUT.sync_tmem


def partial_tile(b, args, token_id, tile_id, thread_id, base, plan):
    p = plan.problem
    K, IDX, EI, L, EL, QN, QR, PART, MAX, SUM = args
    NT = plan.tiles
    KT = plan.top_tiles
    i32 = b.i32
    i64 = b.i64

    def at(pointer, index, n):
        return b.gep(pointer, byte_offset(b, index, n))

    sh = lambda offset: b.gep(base, offset, int32, pointer_type=SHARED_PTR)

    def sts(value, offset, ty=int32x4):
        offset_ptr = sh(offset)
        return b.st(value, offset_ptr, ty, alignment=16 if ty == int32x4 else None, pointer_type=SHARED_PTR)

    # the key list of the tile: the top-k ids (t < KT) or the window
    keys = arith.cmpi(b, ICmp.ULT, tile_id, KT, int32)
    pick = lambda x, y, ty=int32: arith.select(b, keys, x, y, ty)
    tile_id_minus_kt = arith.subi(b, tile_id, KT, int32)
    at0 = arith.muli(b, pick(tile_id, tile_id_minus_kt), BT, int32)
    ids_at = pick(IDX, EI, GLOBAL_PTR)
    length_at = pick(L, EL, GLOBAL_PTR)
    stride = pick(i32(p.topk), i32(p.window))
    count = pick(i32(p.topk), i32(p.window))
    length_at_at = at(length_at, token_id, 4)
    length = b.ld(length_at_at, int32)
    # q (nope 8 atoms, rope 1 atom) and the KV tile: thread (warp w, lane l) takes row r0 = 4 w + l / 8 (and r0 + 16 i of the KV tile), chunk l % 8 of every atom;
    # the q loads are issued first (their latency overlaps the KV tile)
    wid = arith.shrui(b, thread_id, 5, int32)
    lane = arith.andi(b, thread_id, 31, int32)
    wid_offset = arith.muli(b, wid, 4, int32)
    lane_high = arith.shrui(b, lane, 3, int32)
    r0 = arith.addi(b, wid_offset, lane_high, int32)
    chunk = arith.andi(b, lane, 7, int32)

    def row_of(pointer, ts, hs):
        token_id_i64 = arith.cast(b, token_id, int64)
        token_id_offset = arith.muli(b, token_id_i64, ts * 2, int64)
        r0_i64 = arith.cast(b, r0, int64)
        r0_offset = arith.muli(b, r0_i64, hs * 2, int64)
        row_of_base = arith.addi(b, token_id_offset, r0_offset, int64)
        chunk_i64 = arith.cast(b, chunk, int64)
        chunk_offset = arith.muli(b, chunk_i64, 16, int64)
        row_of_base_2 = arith.addi(b, row_of_base, chunk_offset, int64)
        return b.gep(pointer, row_of_base_2)

    qa = row_of(QN, H * D, D)
    qra = row_of(QR, H * ROPE, ROPE)

    def compute_qv(r):
        if r < 8:
            qv_choice = b.gep(qa, 128 * r)
        else:
            qv_choice = qra
        return b.ld(qv_choice, int32x4, alignment=16)

    qv = [compute_qv(r) for r in range(ATOMS)]
    # Clamp before subtracting the tile offset so INT_MIN stays empty.
    count_minsi = arith.minsi(b, count, arith.maxsi(b, length, 0, int32), int32)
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
    chunk_scaled = arith.shli(b, chunk, 3, int32)
    chunk_scaled_i64 = arith.cast(b, chunk_scaled, int64)
    chunk_scaled_2 = arith.shli(b, chunk, 4, int32)
    chunk_index = arith.addi(b, chunk_scaled_2, D + 16, int32)
    nope_at = chunk_scaled_i64
    rope_at = arith.cast(b, chunk_index, int64)
    stores = []
    for i in range(4):
        live = arith.cmpi(b, ICmp.SGT, lim, 16 * i, int32)
        ia0_ptr = b.gep(ia0, 64 * i)
        # A complete index tile can be loaded in parallel with its length.
        # The length and page bounds still predicate every KV access.
        if plan.full_index_tiles:
            ids = b.ld(ia0_ptr, int32, alignment=4)
        else:
            ids = b.ld_if(live, ia0_ptr, default=i32(-1))
        ids_ult_cfg = arith.cmpi(b, ICmp.ULT, ids, i32(p.rows), int32)
        ok = arith.andi(b, live, ids_ult_cfg, int1)
        ids_i64 = arith.cast(b, ids, int64)
        ids_offset = arith.muli(b, ids_i64, i64(656), int64)
        row = b.gep(K, ids_offset)
        row_ptr = b.gep(row, rope_at)
        value_choice = b.ld_if(ok, row_ptr, count=4)
        stores.append((64 * 128 * 8 + 2048 * i, value_choice))

        def compute_scale(k):
            row_ptr = b.gep(row, D + 4 * k)
            scales_choice = b.ld_if(ok, row_ptr, float32)
            return scales_choice

        scales = [compute_scale(k) for k in range(4)]
        for j in range(8):
            row_ptr = b.gep(row, nope_at)
            row_ptr_2 = b.gep(row_ptr, 64 * j)
            pair = b.ld_if(ok, row_ptr_2, count=2)
            stores.append((64 * 128 * j + 2048 * i, [w for word in pair for w in dequant_fp8(b, word, scales[j // 2])]))

        def emit_sts(ok=ok, i=i):
            ok_i8 = arith.cast(b, ok, int8)
            r0_index = arith.addi(b, r0, OFF_VALID + 16 * i, int32)
            return sts(ok_i8, r0_index, int8)

        b.if_(first, emit_sts)
    for offset, words in stores:
        words_vec = vector.from_elements(b, words, int32x4)
        swizzled_index = arith.addi(b, swizzled, offset, int32)
        sts(words_vec, swizzled_index)
    for r in range(ATOMS):
        swizzled_index = arith.addi(b, swizzled, OFF_B + r * H * 128, int32)
        sts(qv[r], swizzled_index)
    nvvm.fence_proxy(b, nvvm.ProxyKind.ASYNC_SHARED, space=nvvm.SharedSpace.SHARED_CTA)
    tmem = sync_tmem(b, base)

    token_id_offset = arith.muli(b, token_id, NT, int32)
    LAYOUT.attend(b, base, thread_id, tmem, arith.addi(b, token_id_offset, tile_id, int32), p.scale, (PART, MAX, SUM))
    nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.BEFORE_THREAD_SYNC)
    nvvm.barrier(b)
    return tmem


SMEM_CORE = SMEM + 64          # + the task slot (OFF_SLOT + 16 of the aligned base, 4 bytes)


def gen_core_kernel(plan, name="mla_core"):
    bs, nprog, nt = plan.problem.batch, plan.blocks, plan.tiles
    np_ = bs * nt
    nc = bs * H * (D // 128)
    b = KernelBuilder([GLOBAL_PTR] * 13)
    *pargs, SINK, OUT, CNT = b.args
    PART, MAX, SUM = pargs[7:]
    i32 = b.i32
    lt = lambda x, y: arith.cmpi(b, ICmp.ULT, x, i32(y) if isinstance(y, int) else y, int32)
    thread_x = b.read_thread_x()
    base = tile_base(b, SMEM_CORE)
    sh = lambda offset: b.gep(base, offset, int32, pointer_type=SHARED_PTR)
    leader = arith.cmpi(b, ICmp.EQ, thread_x, 0, int32)

    def done_at(bi):
        bi_i64 = arith.cast(b, bi, int64)
        bi_offset = arith.muli(b, bi_i64, 4, int64)
        bi_index = arith.addi(b, bi_offset, 8, int64)
        return b.gep(CNT, bi_index)

    def await_row(done):
        def pending():
            count = b.ld(done, int32, alignment=4, ordering=llvm.AtomicOrdering.ACQUIRE,
                         syncscope=llvm.SyncScope.DEVICE)
            return (lt(count, nt),)

        b.while_(pending, lambda: ())

    # Overlap the ticket request with TMEM allocation. Only a fixed
    # number of claims permits wraparound without a separate reset.
    if plan.paired_reduce:

        nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)

        def reserve():
            return [llvm.atomicrmw(b, llvm.AtomicBinOp.UINC_WRAP, CNT, i32(nprog - 1), llvm.AtomicOrdering.MONOTONIC,
                                   int32, GLOBAL_PTR, syncscope=llvm.SyncScope.DEVICE)]
        task_id = b.if_(leader, reserve, lambda: [i32(0)], result_types=[int32])
    setup(b, base, thread_x)
    if plan.paired_reduce:
        b.if_(leader, lambda: b.st(task_id, sh(OFF_SLOT + 16), int32, pointer_type=SHARED_PTR))
    nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.BEFORE_THREAD_SYNC)
    nvvm.barrier(b)
    nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC)
    if not plan.paired_reduce:
        nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)

    def partial(t):
        bi = arith.divui(b, t, nt, int32)
        bi_offset = arith.muli(b, bi, nt, int32)
        partial_tile(b, pargs, bi, arith.subi(b, t, bi_offset, int32), thread_x, base, plan)

        def signal_done():
            llvm.atomicrmw(b, llvm.AtomicBinOp.ADD, done_at(bi), i32(1), llvm.AtomicOrdering.RELEASE,
                           int32, GLOBAL_PTR, syncscope=llvm.SyncScope.DEVICE)

        b.if_(leader, signal_done)
        if not plan.paired_reduce:
            nvvm.barrier(b)

    def combine(t):                    # (b, h, column block) = (c / 64, (c / 4) % 16, c % 4), once the token's NT tiles are done
        c = arith.subi(b, t, np_, int32)
        bi = arith.shrui(b, c, 6, int32)
        done = done_at(bi)

        b.if_(leader, lambda: await_row(done))
        nvvm.barrier(b)
        named = lambda: nvvm.barrier(b, barrier_id=i32(1), number_of_threads=i32(64))

        def emit_combine_rows():
            c_masked = arith.andi(b, c, 63, int32)
            return combine_rows(b, (PART, MAX, SUM, SINK, OUT), bi, arith.shrui(b, c_masked, 2, int32), arith.andi(b, c, 3, int32), thread_x, b.smem_ptr(SMEM_CORE), nt, 0, named)

        b.if_(lt(thread_x, 64), emit_combine_rows)
        nvvm.barrier(b)

    # Claim even the first task dynamically. No waiting task depends on an unscheduled block.
    def take():
        def nxt():
            cnt_atomicrmw = llvm.atomicrmw(b, llvm.AtomicBinOp.ADD, CNT, i32(1), llvm.AtomicOrdering.MONOTONIC, int32, GLOBAL_PTR,
                                           syncscope=llvm.SyncScope.DEVICE)
            nxt_ptr = sh(OFF_SLOT + 16)
            return b.st(cnt_atomicrmw, nxt_ptr, int32, pointer_type=SHARED_PTR)

        b.if_(leader, nxt)
        nvvm.barrier(b)
        value_ptr = sh(OFF_SLOT + 16)
        return (b.ld(value_ptr, int32, pointer_type=SHARED_PTR),)

    def task(t):
        b.if_(lt(t, np_), lambda: partial(t), lambda: combine(t))
        return take()

    if plan.paired_reduce:
        # Claim in arrival order so the first row can always make progress.
        # Use both pairs of warps to reduce adjacent 128-column fragments.
        t = b.ld(sh(OFF_SLOT + 16), int32, pointer_type=SHARED_PTR)
        partial(t)
        row = arith.divui(b, t, nt, int32)
        tile = arith.remui(b, t, nt, int32)

        def reduce_pair():
            done = done_at(row)

            def wait_and_retire():
                await_row(done)
                # All partials were published. The last of the 32 consumers
                # that observed this row resets its counter for replay.
                llvm.atomicrmw(b, llvm.AtomicBinOp.UINC_WRAP, done, i32(nt + 31), llvm.AtomicOrdering.MONOTONIC,
                               int32, GLOBAL_PTR, syncscope=llvm.SyncScope.DEVICE)

            b.if_(leader, wait_and_retire)
            nvvm.barrier(b)
            pair = arith.shrui(b, thread_x, 6, int32)
            local = arith.andi(b, thread_x, 63, int32)
            offset = arith.shli(b, pair, 10, int32)
            shared = b.gep(b.smem_ptr(SMEM_CORE), offset, int32, pointer_type=SHARED_PTR)
            head = arith.shrui(b, tile, 1, int32)
            col = arith.andi(b, arith.muli(b, tile, 2, int32), 3, int32)
            combine_rows(b, (PART, MAX, SUM, SINK, OUT), row, head, arith.addi(b, col, pair, int32),
                         local, shared, nt)

        b.if_(lt(tile, 32), reduce_pair)
    else:
        b.while_(lambda t: (lt(t, np_ + nc), t), task, [(take()[0], int32)], [int32])
    # Only the variable-length queue needs a final counter reset.
    nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC)
    off_slot_ptr = sh(OFF_SLOT)
    tmem = b.ld(off_slot_ptr, int32, pointer_type=SHARED_PTR)

    b.if_(lt(thread_x, 32), lambda: deallocate_tmem(b, tmem, 128, nvvm.CTAGroup.CTA_1))

    def clear():
        for k in range(2 + bs):
            b.st(i32(0), CNT, int32, offset=4 * k, alignment=4)

    def leave():
        cnt_ptr = b.gep(CNT, 4)
        out = llvm.atomicrmw(b, llvm.AtomicBinOp.ADD, cnt_ptr, i32(1), llvm.AtomicOrdering.ACQ_REL, int32, GLOBAL_PTR,
                             syncscope=llvm.SyncScope.DEVICE)
        b.if_(arith.cmpi(b, ICmp.EQ, out, nprog - 1, int32), clear)
    if not plan.paired_reduce:
        b.if_(leader, leave)
    return name, b.func(name, max_threads=128)


def gen_split(plan):
    b = KernelBuilder([GLOBAL_PTR] * 10)
    thread = b.read_thread_x()
    base = tile_base(b, SMEM)
    setup(b, base, thread)
    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)
    tmem = partial_tile(b, b.args, b.read_block_x(), b.read_block_y(), thread, base, plan)
    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)
    b.if_(arith.cmpi(b, ICmp.ULT, thread, 32, int32),
          lambda: deallocate_tmem(b, tmem, 128, nvvm.CTAGroup.CTA_1))
    return "mla_core_partial", b.func("mla_core_partial", max_threads=128)
