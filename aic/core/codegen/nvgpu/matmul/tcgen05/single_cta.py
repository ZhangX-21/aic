"""Single-CTA TF32 for one wave of independent output tiles on SM100."""

from aic.core.codegen.dtypes import GENERIC_PTR, GLOBAL_PTR, SHARED_PTR, index, int1, int16, int32, int64, vector
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.nvgpu.sm100 import tcgen05_gemm_ops as tcgen05
from aic.core.dialects import arith, gpu, llvm, nvvm
from aic.core.dialects.arith import ICmp

_STAGE_K = 32
_ROW_BYTES = _STAGE_K * 4


def _pipeline_groups(k, stages, group, leading_empty_stages=0):
    """Static (cycle, barrier slot, stage range) shared by TMA and MMA, including a short tail."""
    # Leave initial physical stages unused only on the first pass. For 64 tiles
    # in groups of three, this balances the ends (2, 3, ..., 3, 2) without padding K.
    blocks = (k + _STAGE_K - 1) // _STAGE_K + leading_empty_stages
    slots = stages // group
    for start in range(0, blocks, stages):
        # The last slot owns any extra stage (e.g. 2+2+2+3), with one parity per cycle.
        for slot in range(slots):
            stage = slot * group
            if start + stage >= blocks:
                return
            end = stages if slot == slots - 1 else stage + group
            first = leading_empty_stages if start == slot == 0 else stage
            yield start // stages, slot, range(first, min(end, blocks - start))


def emit_single_cta_tf32_gemm(plan, name, stage_output_chunk, *, arrays=(), writeback=None):
    """One output tile per CTA or CTA pair. One accumulator lives for the entire K loop."""
    p, schedule = plan.problem, plan.schedule
    parts = schedule.parts
    n, k = p.n, p.k // parts
    bm, bn, stages, group = schedule.block_m, schedule.block_n, schedule.stages, schedule.k_group
    producer_warp, paired = schedule.producer_warp, schedule.paired_cta
    leading_empty_stages, elect_lane = schedule.leading_empty_stages, schedule.elect_lane
    count = 2 if paired else 1
    cta_group = nvvm.CTAGroup.CTA_2 if paired else nvvm.CTAGroup.CTA_1
    transfer_group = cta_group if paired else None
    storage = plan.storage
    a_bytes, stage_bytes = storage.a_bytes, storage.stage_bytes
    slots, scratch, smem = storage.slots, storage.scratch, storage.smem
    args = [a.mr() for a in arrays] if arrays else [GLOBAL_PTR] * 3
    b = KernelBuilder(args + [GENERIC_PTR])
    writer = writeback.bind(b, b.bind_arrays(arrays), 4) if writeback else None
    tid = b.thread_x_index()
    row0 = arith.muli(b, b.block_y_index(), bm, index)
    if paired:
        # The pair shares an MMA. Each rank supplies 64 rows of A and 64 columns of B.
        rank = b.read_cluster_rank()
        root = arith.cmpi(b, ICmp.EQ, rank, 0, int32)
        row0 = arith.addi(b, row0, arith.muli(b, arith.cast(b, rank, index), 64, index), index)
    row0_i32 = arith.cast(b, row0, int32)
    col0 = arith.muli(b, b.block_x_index(), bn, index)
    sm = b.smem_base(smem, alignment=tcgen05.SWIZZLED_TILE_ALIGNMENT)
    bars = arith.addi(b, sm, scratch, index)

    # Full and empty barriers per slot, then MMA completion and the TMEM address.
    done = 2 * slots
    tmem_slot = tcgen05.mbarrier_ptr(b, bars, done + 1)
    ta, tb, tc = tcgen05.tensor_map_addresses(b, b.args[-1], 3)
    # The 2D map clips the last row segment to N. Aligned widths use a
    # single 3D transfer covering all 32-column groups of the tile.
    if n % 32:
        b_cols = [arith.cast(b, arith.addi(b, col0, j, index), int32) for j in range(0, bn, 32)]
    else:
        b_group = arith.cast(b, arith.shrui(b, col0, 5, index), int32)

    # In the narrow warp-specialized pipeline, the final writer warp owns
    # TMEM. All readers participate in the existing output publication barrier.
    writer_owned = producer_warp == 3 and bn == 64 and parts == 1 and not arrays and writeback is None
    overlap = bn == 64 or n % bn == 0
    if overlap:
        warp_id = arith.shrui(b, tid, 5, index)
        alloc_warp = arith.cmpi(b, ICmp.EQ, warp_id, 7 if writer_owned else 2, index)
    else:
        alloc_warp = arith.cmpi(b, ICmp.ULT, tid, 32, index)

    def run_role(warp, body):
        # Enter uniformly before electing one issuer for the entire instruction
        # sequence. A lane-ID predicate can force a separate ELECT per MMA.
        if elect_lane:
            active = arith.cmpi(b, ICmp.EQ, warp_id, warp, index)
            b.if_(active, lambda: b.if_(nvvm.elect_sync(b), body))
        else:
            b.if_(arith.cmpi(b, ICmp.EQ, tid, 32 * warp, index), body)

    if parts > 1:
        part = b.block_z_index()
        part_i32 = arith.cast(b, part, int32)
        k_base = arith.cast(b, arith.muli(b, part, k, index), int32)
    pipeline = tuple(_pipeline_groups(k, stages, group, leading_empty_stages))

    def load_tma_slot(cycle, i, transfers):
        if cycle:
            b.wait_parity(tcgen05.mbarrier_ptr(b, bars, slots + i), b.i32((cycle - 1) & 1))
        dest = tcgen05.mbarrier_ptr(b, bars, i)
        size = b.i32(count * stage_bytes * len(transfers))
        if paired:
            # Both ranks signal rank zero. Only rank zero issues the MMA.
            def signal_root():
                nvvm.mbarrier_arrive_expect_tx(b, dest, size)

            b.if_(root, signal_root)
            dest = llvm.addrspacecast(b, nvvm.mapa(b, dest, b.i32(0)), nvvm.SHARED_CLUSTER, SHARED_PTR)
        else:
            nvvm.mbarrier_arrive_expect_tx(b, dest, size)
        for j in transfers:
            offset = (cycle * stages + j - leading_empty_stages) * _STAGE_K
            kc = arith.addi(b, k_base, offset, int32) if parts > 1 else b.i32(offset)
            address = arith.cast(b, arith.addi(b, sm, j * stage_bytes, index), int32)
            b.tma_load(address, ta, dest, [kc, row0_i32], group=transfer_group)
            if n % 32:
                for g, col in enumerate(b_cols):
                    b.tma_load(arith.addi(b, address, a_bytes + g * 32 * _ROW_BYTES, int32), tb, dest, [col, kc],
                               group=transfer_group)
            else:
                b.tma_load(arith.addi(b, address, a_bytes, int32), tb, dest, [b.i32(0), kc, b_group],
                           group=transfer_group)

    # The owner allocates tensor memory while the producer starts TMA. Start the
    # wide tile after one slot so the first MMA can issue sooner.
    prefill = (1 if bn == 256 else 2) if overlap and not paired else 0

    def prefill_pipeline():
        tcgen05.prefetch_tensor_maps(b, ta, tb, tc)
        tcgen05.init_gemm_barriers(b, bars, done + 1)
        for entry in pipeline[:prefill]:
            load_tma_slot(*entry)

    if paired:
        # Publish both ranks' barriers first. Overlap the cluster rendezvous
        # with TMEM allocation, then start TMA before the local TMEM fence.
        run_role(producer_warp, prefill_pipeline)
        nvvm.cluster_arrive(b, aligned=True)
    b.if_(alloc_warp, lambda: tcgen05.allocate_tmem(b, tmem_slot, bn, cta_group))
    if paired:
        nvvm.cluster_wait(b, aligned=True)
        run_role(producer_warp, lambda: load_tma_slot(*pipeline[0]))
    else:
        run_role(producer_warp, prefill_pipeline)
    tcgen05.sync_tmem_allocation(b)
    tmem = b.ld(tmem_slot, int32, pointer_type=SHARED_PTR)

    def load_remaining_slots():
        for entry in pipeline[1 if paired else prefill:]:
            load_tma_slot(*entry)

    def emit_mma_loop():
        d = tcgen05.tmem_ptr_from_column(b, tmem)
        inst = tcgen05.mma_f32_descriptor(bm, count * bn, tf32=True)
        byte_address = arith.andi(b, sm, 0x3FFFF, index)
        address_16b = arith.shrui(b, byte_address, 4, index)
        addr = arith.cast(b, address_16b, int64)
        da = arith.ori(b, addr, tcgen05.K_MAJOR_LAYOUT, int64)
        db = arith.ori(b, addr, tcgen05.TF32_MN_MAJOR_LAYOUT, int64)

        def commit(slot):
            mask = b.const(3, int16) if paired else None
            nvvm.tcgen05_commit(b, tcgen05.mbarrier_ptr(b, bars, slot), multicast_mask=mask, group=transfer_group)

        # Each stage feeds four K=8 MMA instructions.
        for group_id, (cycle, i, transfers) in enumerate(pipeline):
            b.wait_parity(tcgen05.mbarrier_ptr(b, bars, i), b.i32(cycle & 1))
            nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC)
            for j in transfers:
                offset = j * stage_bytes // 16
                for step in range(4):
                    a = arith.addi(b, da, offset + step * 2, int64)
                    w = arith.addi(b, db, offset + a_bytes // 16 + step * 64, int64)
                    accumulate = b.const(int(cycle != 0 or j != leading_empty_stages or step != 0), int1)
                    nvvm.tcgen05_mma(b, d, a, w, b.i32(inst), accumulate, nvvm.Tcgen05MMAKind.TF32, cta_group)
            if group_id + slots < len(pipeline):
                commit(slots + i)
        commit(done)

    run_role(producer_warp, load_remaining_slots)
    if paired:
        b.if_(root, lambda: run_role(1, emit_mma_loop))
        col0 = arith.andi(b, col0, -128, index)
    else:
        run_role(1, emit_mma_loop)

    def release_tmem():
        b.if_(alloc_warp, lambda: tcgen05.deallocate_tmem(b, tmem, bn, cta_group))

    def stage_half_rows(base, col, buf, warp_row, row):
        # Each warp covers 16 rows. The two half-warps own adjacent 16-column stripes.
        ptr = tcgen05.tmem_ptr_from_column(b, arith.addi(b, base, col, int32))
        ty = vector(16, int32)
        chunk = nvvm.tcgen05_ld(b, ptr, nvvm.Tcgen05LdStShape.SHAPE_16X32BX2, ty, offset=b.i64(16))
        nvvm.tcgen05_wait(b, nvvm.Tcgen05WaitKind.LOAD)
        r = arith.addi(b, arith.shrui(b, warp_row, 1, index), arith.andi(b, row, 15, index), index)
        start = arith.addi(b, buf, arith.muli(b, r, 128, index), index)
        stripe = arith.shrui(b, arith.andi(b, row, 16, index), 2, index)
        shift = arith.xori(b, arith.andi(b, r, 7, index), stripe, index)
        for g in range(4):
            dst = arith.addi(b, start, arith.muli(b, arith.xori(b, shift, g, index), 16, index), index)
            words = [llvm.extractelement(b, chunk, b.i32(4 * g + i), ty) for i in range(4)]
            b.store_words(arith.cast(b, dst, int32), words, shared=True)

    def write_output_tile():
        row = arith.subi(b, tid, 128, index)
        leader = arith.cmpi(b, ICmp.EQ, row, 0, index)
        b.wait_parity(tcgen05.mbarrier_ptr(b, bars, done), b.i32(0))
        nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC)
        warp_row = arith.andi(b, row, 96, index)
        row_offset = arith.shli(b, warp_row, 16, index)
        base = arith.addi(b, tmem, arith.cast(b, row_offset, int32), int32)
        for col in range(0, bn, 32):
            if bm == 128:
                chunk, = tcgen05.load_accumulator_chunks(b, base, col)
            # The final MMA commit retired all input reads. Reuse the first 32 KiB for C.
            buf = arith.addi(b, sm, (col // 32 % 2) * 16384, index)
            if col >= 64:
                tcgen05.wait_output_buffer(b, leader)
            if bm == 64:
                stage_half_rows(base, col, buf, warp_row, row)
            else:
                words = tcgen05.accumulator_words(b, chunk)
                stage_output_chunk(b, writer, words, buf, row, row0, col0, col)

            def issue_tma_store():
                # The second 64 writer rows hold the upper 64 columns of the same rows.
                for half in range(count):
                    column = arith.addi(b, col0, col + half * bn, index)
                    coords = [arith.cast(b, column, int32), row0_i32]
                    if parts > 1:
                        coords.append(part_i32)
                    src = arith.addi(b, buf, half * a_bytes, index) if half else buf
                    nvvm.cp_async_bulk_tensor_global_shared_cta(
                        b, llvm.inttoptr(b, tc), b.shared(arith.cast(b, src, int32)), coords)

            if writer_owned and col + 32 == bn:
                # Every TMEM load has completed. Order those reads before
                # the 128-writer barrier inside publish_output_tile.
                nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.BEFORE_THREAD_SYNC)
            tcgen05.publish_output_tile(b, leader, issue_tma_store)
        if writer_owned:
            # The store now reads shared memory only. MMA completion was
            # observed by every writer before the first accumulator load.
            release_tmem()
        if not paired:
            b.if_(leader, lambda: nvvm.cp_async_bulk_wait_group(b, 0, read=True))

    b.if_(arith.cmpi(b, ICmp.UGE, tid, 128, index), write_output_tile)
    if not writer_owned:
        nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.BEFORE_THREAD_SYNC)
        gpu.barrier(b)
        release_tmem()
    if paired:
        # All remote input reads and MMA notifications have retired. The final
        # rendezvous publishes no data. Each TMA issuer drains its own shared
        # buffers after the rendezvous and before its CTA exits.
        nvvm.cluster_arrive_relaxed(b, aligned=True)
        nvvm.cluster_wait(b, aligned=True)
        issuer = arith.cmpi(b, ICmp.EQ, tid, 128, index)
        b.if_(issuer, lambda: nvvm.cp_async_bulk_wait_group(b, 0, read=True))
    return b.func(name, cluster=(2, 1, 1) if paired else None), plan.grid, (256, 1, 1), smem
