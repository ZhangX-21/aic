"""sm_100 persistent 2-CTA FP8 and TF32 GEMM generator (TMA + warp specialization + cta_group::2), the compiler version of the CUDA prototype
tc100_v4.cu (scripts/fp8). TF32 loads row-major A and B via TMA, with 32 K values per stage and 8 per MMA.
The FP32 result is staged in 32-column chunks for TMA stores. The FP8 path uses 64-column BF16 chunks.
For FP8 one cluster of two CTAs computes a 256 x BN tile of C[M,N] (bf16) = A[M,K] (e4m3) @ B[N,K]^T (e4m3):

  warp 0   TMA producer: one thread loads A (128 rows) and half of B (BN/2 rows) of each CTA into the 128 B swizzled stage ring
  warp 1   MMA issuer: one thread of the leader CTA issues tcgen05.mma.cta_group::2 (M = 256, N = BN, K = 32 for FP8, 8 for TF32)
  warp 2   tensor memory allocation (2 * BN columns: two accumulator stages), released at the end
  warps 4-7  epilogue: tcgen05.ld, scales, bf16 stores, then the accumulator stage is handed back to the MMA warp
  warps 8-11 (scaled="block" only) write the UE8M0 scale factors of A (per token and 128 k) and B (per 128 x 128 block) into tensor memory
             for kind::mxf8f6f4.block_scale, one warp per lane quadrant

mbarriers: full[s] (TMA bytes of both CTAs land on the leader's barrier, `cta_group::2` TMA), empty[s] (tcgen05.commit multicast to both
CTAs), tfull[a] (accumulator a complete, multicast), tempty[a] (epilogue of both CTAs done reading, 256 arrivals on the leader). The CTA
pairs walk the (M/256 x N/BN) tiles statically (pair, pair + P, ...) with grouped rasterization. The tensor maps (four for TF32, five for FP8) are the last kernel parameter %TM, a by-value block in parameter space encoded by the host for the tensors of the call (cached by the three
data pointers) and addressed through cvta.param, like a __grid_constant__ CUtensorMap in CUDA: no copy, patch or fence in the kernel, and a CUDA graph
captures the block with the other parameters.
By default each pair is a cluster. TF32 can group two pairs in a four-CTA cluster to multicast B.
Both MMA issuers must release a shared stage before either producer overwrites it.
"""

from aic.core.codegen.dtypes import (
    GENERIC_PTR,
    GLOBAL_PTR,
    SHARED_PTR,
    float32,
    index,
    int1,
    int16,
    int32,
    int32x4,
    int64,
)
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.nvgpu.sm100.tcgen05_gemm_ops import (
    K_MAJOR_LAYOUT,
    SWIZZLED_TILE_ALIGNMENT,
    TF32_MN_MAJOR_LAYOUT,
    accumulator_words,
    allocate_tmem,
    deallocate_tmem,
    emit_k_blocks,
    load_accumulator_chunks,
    mma_f32_descriptor,
    pack_bf16_accumulators,
    prefetch_tensor_maps,
    publish_output_tile,
    tensor_map_addresses,
    tmem_ptr_from_column,
    wait_output_buffer,
)
from aic.core.codegen.packing import as_float
from aic.core.dialects import arith, gpu, llvm, llvm_intrinsics, nvvm
from aic.core.dialects.arith import ICmp

from ..common.fp8 import validate_fp8_tile
from .storage import BKB, BM, persistent_layout

THREADS = 256
GROUP = 8


def emit_persistent_cta_pair_gemm(M, N, K, BN, stages, pairs, name, scaled=False):
    validate_fp8_tile(2, stages, (2 * BM, BN, BKB), (M, N, K), scaled)
    storage, waves = persistent_layout(M, N, K, BN, stages, pairs, block=scaled == "block")
    return _emit_pair(M, N, K, BN, stages, name, storage, waves, (2 * waves.pairs, 1, 1), scaled=scaled)


def emit_persistent_tf32(plan, name, stage_tf32_output, arrays, writeback):
    p, s = plan.problem, plan.schedule
    return _emit_pair(p.m, p.n, p.k, s.block_n, s.stages, name, plan.storage, plan.waves, plan.grid,
                      stage_tf32_output=stage_tf32_output, arrays=arrays, writeback=writeback,
                      full_cycles=s.full_cycles, multicast_b=s.multicast_b, fast_wait=s.fast_wait, group_m=s.group_m)


def _emit_pair(M, N, K, BN, stages, name, storage, waves, grid, *, scaled=False, stage_tf32_output=None,
               arrays=(), writeback=None, full_cycles=False, multicast_b=False, fast_wait=False, group_m=GROUP):
    """Both formats use 128 bytes per K stage and 16 KiB per output buffer."""
    tf32 = stage_tf32_output is not None
    bk = 32 if tf32 else BKB
    chunk_cols = 32 if tf32 else 64
    half_chunks = 128 // chunk_cols
    blk = scaled == "block"
    nk = K // bk
    ntm = M // (2 * BM)
    ntn = -(-N // BN)
    pairs, nfull, split = waves.pairs, waves.full_waves, waves.split
    BNH = BN // 2
    nthreads = THREADS
    a_bytes = storage.a_bytes
    b_bytes = storage.b_bytes
    stage_bytes = storage.stage_bytes
    tiles_bytes = storage.tiles_bytes
    nsb = storage.nsb
    sfw = storage.sfw
    acc_stages = storage.acc_stages
    nsg = storage.nsg
    sf_smem = storage.sf_smem
    tmem_cols = storage.tmem_cols
    nbar = storage.nbar
    bar_bytes = storage.bar_bytes
    c_bytes = storage.c_bytes
    smem = storage.smem
    # A, B, C (SA, SB), then the tensor map block: the last parameter, by value in parameter space (see tensor_map_param)
    args = [a.mr() for a in arrays] if arrays else [GLOBAL_PTR] * (5 if scaled else 3)
    b = KernelBuilder(args + [GENERIC_PTR])
    writer = writeback.bind(b, b.bind_arrays(arrays), 4) if writeback else None
    TM = b.args[-1]
    c0 = b.index(0)
    c1 = b.index(1)
    block_x = b.block_x_index()
    thread_x = b.thread_x_index()
    sm = b.smem_base(smem, alignment=SWIZZLED_TILE_ALIGNMENT)
    cbuf0 = arith.addi(b, sm, tiles_bytes, index)
    bar0 = arith.addi(b, cbuf0, c_bytes, index)                        # full[0..S), empty[0..S), tfull[2], tempty[2]
    slot = arith.addi(b, bar0, bar_bytes, index)
    slot_index = arith.addi(b, slot, 16 + 127, index)
    sfbuf0 = arith.andi(b, slot_index, -128, index)      # scale words in shared memory (block scaling)
    barrier_offset = lambda i: arith.addi(b, bar0, 8 * i, index)                  # index of barrier i (static)

    def stage_barrier_offset(base, i):
        barv_const = b.index(8 * base)
        i_offset = arith.muli(b, i, 8, index)
        i_index = arith.addi(b, barv_const, i_offset, index)
        return arith.addi(b, bar0, i_index, index)   # dynamic slot i of a group

    FULL = 0
    EMPTY = stages
    TFULL = 2 * stages
    TEMPTY = 2 * stages + acc_stages
    SFFULL = 2 * stages + 2 * acc_stages
    SFEMPTY = SFFULL + nsg
    SFRDY = SFFULL + 3 * nsg          # (SFLD = SFFULL + 2 * nsg is reserved)
    slot32 = arith.cast(b, slot, int32)
    # the tensor maps (A, B, C, B with half the rows, C with 32 columns: 5 x 128 bytes) are a kernel parameter in parameter space, encoded by the host for the
    # tensors of the call (the PTX declaration of %TM is rewritten by tensor_map_param, the address is its cvta.param): no copy, patch or fence in the kernel
    ta64, tb64, c64, tb2_64, c32_64 = tensor_map_addresses(b, TM, 5)
    if scaled:
        sa64 = b.ptr_to_i64(b.args[3])
        sb64 = b.ptr_to_i64(b.args[4])
    warp = arith.shrui(b, thread_x, 5, index)
    lane = arith.andi(b, thread_x, 31, index)
    cluster_rank = b.read_cluster_rank()
    leader = arith.andi(b, cluster_rank, -2, int32) if multicast_b else b.i32(0)
    local_rank = arith.andi(b, cluster_rank, 1, int32) if multicast_b else cluster_rank
    rank = arith.cast(b, local_rank, index)
    if multicast_b:
        # CTAs 0 and 1 load the two B halves into (0,2) and (1,3).
        first_pair = arith.cmpi(b, ICmp.EQ, leader, 0, int32)
        b_mask = arith.select(b, arith.cmpi(b, ICmp.EQ, local_rank, 0, int32), b.const(5, int16), b.const(10, int16), int16)
        pair_mask = arith.select(b, first_pair, b.const(3, int16), b.const(12, int16), int16)
    else:
        pair_mask = b.const(3, int16)
    pair = arith.shrui(b, block_x, c1, index)
    is_warp2 = arith.cmpi(b, ICmp.EQ, warp, 2, index)
    is_t0 = arith.cmpi(b, ICmp.EQ, thread_x, c0, index)
    is_leader = arith.cmpi(b, ICmp.EQ, rank, c0, index)
    # Only the first tail_pairs have one extra tile. A split tile uses two pairs.
    tail_pairs = waves.tail_pairs
    # When every output has its own TMEM slot, there is no reuse to signal
    # and the exit rendezvous need not publish remote empty-barrier updates.
    private_slots = (tf32 and not arrays and writeback is None and not multicast_b
                     and nfull + int(tail_pairs > 0) <= acc_stages)
    if tail_pairs == 0 or tail_pairs == pairs:
        n_it = b.index(nfull + int(tail_pairs == pairs))
    else:
        n_it = arith.select(b, arith.cmpi(b, ICmp.ULT, pair, tail_pairs, index), b.index(nfull + 1), b.index(nfull), index)

    # --- tensor memory (2 accumulator stages), mbarrier init
    b.if_(is_warp2, lambda: allocate_tmem(b, b.shared(slot32), tmem_cols, nvvm.CTAGroup.CTA_2))
    is_warp3 = arith.cmpi(b, ICmp.EQ, warp, 3, index)
    sel = lambda cond, x, y, ty=index: arith.select(b, cond, x, y, ty)

    def tile_coords(it):
        """(tm, tn, half, is_half) of the tile of iteration `it` (grouped rasterization over group_m rows of tiles). In the tail wave of a split
        schedule the iteration is a half tile: tile nfull * pairs + pair // 2, columns [128 * (pair % 2), +128) of its 256."""
        it_offset = arith.muli(b, it, pairs, index)
        t = arith.addi(b, pair, it_offset, index)
        half = c0
        is_h = None
        if split:
            is_h = arith.cmpi(b, ICmp.UGE, it, nfull, index)
            t_const = b.index(nfull * pairs)
            pair_high = arith.shrui(b, pair, c1, index)
            t_base = arith.addi(b, t_const, pair_high, index)
            t = sel(is_h, t_base, t)
            pair_masked = arith.andi(b, pair, c1, index)
            half = sel(is_h, pair_masked, c0)
        if ntm % group_m == 0:
            # Full groups have a constant divisor, including in the last wave.
            group = arith.divui(b, t, group_m, index)
            row = arith.addi(b, arith.muli(b, arith.divui(b, group, ntn, index), group_m, index), arith.remui(b, t, group_m, index), index)
            return row, arith.remui(b, group, ntn, index), half, is_h
        per = group_m * ntn
        t_div_per = arith.divui(b, t, per, index)
        first = arith.muli(b, t_div_per, group_m, index)
        group_const = b.index(group_m)
        ntm_minus_first = arith.subi(b, ntm, first, index)
        gm = arith.minui(b, group_const, ntm_minus_first, index)
        r = arith.remui(b, t, per, index)
        r_mod_gm = arith.remui(b, r, gm, index)
        return (arith.addi(b, first, r_mod_gm, index), arith.divui(b, r, gm, index), half, is_h)

    def tile_start_col(tn, half):
        tn_offset = arith.muli(b, tn, BN, index)
        half_offset = arith.muli(b, half, 128, index)
        return arith.addi(b, tn_offset, half_offset, index)

    def cta_start_row(tm):
        tm_offset = arith.muli(b, tm, 2 * BM, index)
        rank_offset = arith.muli(b, rank, BM, index)
        return arith.addi(b, tm_offset, rank_offset, index)

    if blk:
        ngrp = nk // 4
        ahead = min(4, nsg - 2)

        def load_scale_words(h):
            """scale group h (four k-blocks = one 32 bit word of every scale row): the 32 lanes of warp 3 read the words of this CTA's 128 rows of A (lane
            l: rows l, 32 + l, 64 + l, 96 + l, the [lane][column] layout of tcgen05.cp 32x128b) and of the BN / 128 blocks of B and write them to the shared
            memory slot of the group (no barrier needed: only this warp reads them back, through tcgen05.cp issued after bar.warp.sync)"""
            hs = arith.remui(b, h, nsg, index)
            tm, tn, half, is_h = tile_coords(arith.divui(b, h, ngrp, index))
            kq = arith.remui(b, h, ngrp, index)
            n0 = tile_start_col(tn, half)
            hs_offset = arith.muli(b, hs, sf_smem, index)
            buf = arith.addi(b, sfbuf0, hs_offset, index)
            r0 = cta_start_row(tm)
            wa = []
            for c in range(4):
                r0_index = arith.addi(b, r0, 32 * c, index)
                row = arith.addi(b, r0_index, lane, index)
                row_offset = arith.muli(b, row, ngrp, index)
                addr_base = arith.addi(b, row_offset, kq, index)
                row_offset_2 = arith.muli(b, addr_base, 4, index)
                addr = arith.addi(b, sa64, arith.cast(b, row_offset_2, int64), int64)
                addr_ptr = b.global_ptr(addr)
                wa.append(b.ld(addr_ptr, int32, alignment=4, invariant=True))
            lane_offset = arith.muli(b, lane, 16, index)
            dst_base = arith.addi(b, buf, lane_offset, index)
            dst = arith.cast(b, dst_base, int32)
            b.store_words(dst, wa, shared=True)
            for j in range(nsb):             # one scale per 128 columns: the same word in the four columns of a copy
                n0_div_128 = arith.divui(b, n0, 128, index)
                blk_j_base = arith.addi(b, n0_div_128, j, index)
                blk_j = arith.minui(b, blk_j_base, N // 128 - 1, index)   # columns beyond N
                blk_j_offset = arith.muli(b, blk_j, ngrp, index)
                addr_base = arith.addi(b, blk_j_offset, kq, index)
                blk_j_offset_2 = arith.muli(b, addr_base, 4, index)
                addr = arith.addi(b, sb64, arith.cast(b, blk_j_offset_2, int64), int64)
                addr_ptr = b.global_ptr(addr)
                wv = b.ld(addr_ptr, int32, alignment=4, invariant=True)
                buf_index = arith.addi(b, buf, 512 * (1 + j), index)
                lane_offset = arith.muli(b, lane, 16, index)
                dstb_base = arith.addi(b, buf_index, lane_offset, index)
                dstb = arith.cast(b, dstb_base, int32)
                b.store_words(dstb, [wv, wv, wv, wv], shared=True)
            nvvm.fence_proxy(b, nvvm.ProxyKind.ASYNC_SHARED, space=nvvm.SharedSpace.SHARED_CTA)
            nvvm.bar_warp_sync(b, b.i32(-1))

        # the first groups are read before the barrier initialisation and the cluster barrier: the global loads overlap the prologue
        total_g0 = arith.muli(b, n_it, ngrp, index)

        def prefill_scale_groups():
            for h in range(ahead):
                b.if_(arith.cmpi(b, ICmp.ULT, h, total_g0, index), lambda h=h: load_scale_words(b.index(h)))

        b.if_(is_warp3, prefill_scale_groups)

    def init_barriers():
        for i in range(nbar):
            cnt = 256 if TEMPTY <= i < TEMPTY + acc_stages else 2 if blk and i >= SFRDY else 1      # epilogue threads of both CTAs, SFRDY: both CTAs' scale loaders
            if multicast_b and EMPTY <= i < TFULL:
                cnt = 2  # both MMA issuers must finish before either producer reuses the slot
            i_bar = barrier_offset(i)
            i_i32 = arith.cast(b, i_bar, int32)
            i_ptr = b.shared(i_i32)
            nvvm.mbarrier_init(b, i_ptr, b.i32(cnt))
        nvvm.fence_mbarrier_init(b)

    b.if_(is_t0, init_barriers)
    nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.BEFORE_THREAD_SYNC)
    nvvm.cluster_arrive(b, aligned=True)
    nvvm.cluster_wait(b, aligned=True)
    gpu.barrier(b)
    nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC)
    slot32_ptr = b.shared(slot32)
    tmem = b.ld(slot32_ptr, int32, pointer_type=SHARED_PTR)

    def wait_for_phase(addr_idx, parity_i32):
        """Trap on the 4,000,001st failed parity check so a broken pipeline cannot hang the GPU."""
        addr_idx_i32 = arith.cast(b, addr_idx, int32)
        barrier = b.shared(addr_idx_i32)

        def pending():
            ready = nvvm.mbarrier_try_wait(b, barrier, parity_i32, state_type=int32)
            return arith.xori(b, ready, b.const(1, int1), int1)

        def retry(count):
            b.if_(arith.cmpi(b, ICmp.EQ, count, 4000000, int32), lambda: llvm_intrinsics.trap(b))
            return (arith.addi(b, count, 1, int32),)

        def poll():
            initial = int(fast_wait)
            b.while_(lambda count: (pending(), count), retry, [(b.i32(initial), int32)], [int32])

        # A ready stage can bypass the counted retry loop.
        if fast_wait:
            b.if_(pending(), poll)
        else:
            poll()

    def parity(n):
        n_masked = arith.andi(b, n, c1, index)
        return arith.cast(b, n_masked, int32)

    # a wait for phase n // count of a barrier ring slot, skipped for the first use of the slot (n < count)

    def wait_for_slot_reuse(base, slot_, n, count):

        def emit_wait():
            base_barv = stage_barrier_offset(base, slot_)
            n_div_count = arith.divui(b, n, count, index)
            c1_delta = arith.subi(b, n_div_count, c1, index)
            n_parity = parity(c1_delta)
            return wait_for_phase(base_barv, n_parity)
        return b.if_(arith.cmpi(b, ICmp.UGE, n, count, index), emit_wait)

    # ---------------------------------------------------------------- warp 0, lane 0: TMA producer
    def emit_k_pipeline(it, body):
        """Use the same ring slot and barrier phase for both sides of the pipeline."""
        if full_cycles:
            # TMA zero-fills both operands beyond K. Completing the last cycle
            # lets every persistent output tile start at slot zero.
            cycles = -(-nk // stages)

            def cycle(r):
                phase = arith.addi(b, arith.muli(b, it, cycles, index), r, index)
                start = arith.muli(b, r, stages, index)
                for slot in range(stages):
                    body(arith.addi(b, start, slot, index), b.index(slot), phase)

            b.for_(c0, b.index(cycles), c1, cycle)
            return

        def visit(kb):
            position = arith.addi(b, arith.muli(b, it, nk, index), kb, index)
            body(kb, arith.remui(b, position, stages, index), arith.divui(b, position, stages, index))

        if tf32 and nk >= 32 and nk % 8 == 0:
            def step(k):
                for i in range(8):
                    visit(arith.addi(b, k, i, index))

            b.for_(c0, b.index(nk), b.index(8), step)
        else:
            emit_k_blocks(b, nk, visit)

    def load_operand_tiles():
        prefetch_tensor_maps(b, ta64, tb64)
        if split:
            prefetch_tensor_maps(b, tb2_64)

        def load_operand_tile(it):
            tm, tn, half, is_h = tile_coords(it)
            row_a = arith.cast(b, cta_start_row(tm), int32)
            n0 = tile_start_col(tn, half)
            if split:
                tbs = sel(is_h, tb2_64, tb64, int64)
                is_h_selected = sel(is_h, b.index(BNH // 2), b.index(BNH))
                rank_offset = arith.muli(b, rank, is_h_selected, index)
                row_b_base = arith.addi(b, n0, rank_offset, index)
                row_b = arith.cast(b, row_b_base, int32)
                thread_x_bytes = sel(is_h, b.i32(2 * (a_bytes + b_bytes // 2)), b.i32(2 * stage_bytes), int32)
            else:
                tbs = tb64
                thread_x_bytes = b.i32(2 * stage_bytes)
                rank_offset = arith.muli(b, rank, BNH, index)
                row_b_base = arith.addi(b, n0, rank_offset, index)
                row_b = arith.cast(b, row_b_base, int32)

            def load_k_block(kb, s, phase):
                if blk:
                    gkb = arith.addi(b, arith.muli(b, it, nk, index), kb, index)

                def wait_for_empty_stage():
                    empty_barv = stage_barrier_offset(EMPTY, s)
                    wait_for_phase(empty_barv, parity(arith.subi(b, phase, 1, index)))
                    if blk:       # the k-block that used this stage before is done: if it was the last of a group, the scale factor slots of that group are free
                        kd = arith.subi(b, gkb, stages, index)
                        def release_scales():
                            kd_div_4 = arith.divui(b, kd, 4, index)
                            slot = arith.remui(b, kd_div_4, nsg, index)
                            sfempty_barv = stage_barrier_offset(SFEMPTY, slot)
                            sfempty_i32 = arith.cast(b, sfempty_barv, int32)
                            sfempty_ptr = b.shared(sfempty_i32)
                            nvvm.mbarrier_arrive(b, sfempty_ptr)

                        kd_mod_4 = arith.remui(b, kd, 4, index)
                        b.if_(arith.cmpi(b, ICmp.EQ, kd_mod_4, 3, index), release_scales)

                b.if_(arith.cmpi(b, ICmp.NE, phase, 0, index), wait_for_empty_stage)
                if blk:
                    # The scale factors of a group are in tensor memory (copied, SFFULL) before the first stage of the group is loaded, so the full barrier of
                    # that stage also means "scale factors ready" and the MMA thread needs no wait of its own: a wait on the MMA thread costs about 250 cycles
                    # even when the barrier is complete, in front of the MMAs, and summed to 5 us at 4096^3 (the producer runs ahead, its latency is hidden).
                    # The MMA thread waits for the very first group only, so that the first stages are not held back at the start of the kernel.
                    gkb_mod_4 = arith.remui(b, gkb, 4, index)
                    gkb_eq_c0 = arith.cmpi(b, ICmp.EQ, gkb_mod_4, c0, index)
                    gkb_ugt_c0 = arith.cmpi(b, ICmp.UGT, gkb, c0, index)
                    gate = arith.all_of(b, [gkb_eq_c0, gkb_ugt_c0])

                    def scales_ready():
                        gkb_div_4 = arith.divui(b, gkb, 4, index)
                        gsp = arith.remui(b, gkb_div_4, nsg, index)
                        sffull_barv = stage_barrier_offset(SFFULL, gsp)
                        gkb_div_4 = arith.divui(b, gkb, 4, index)
                        nsg_group = arith.divui(b, gkb_div_4, nsg, index)
                        gkb_parity = parity(nsg_group)
                        wait_for_phase(sffull_barv, gkb_parity)

                    b.if_(gate, scales_ready)
                full_barv = stage_barrier_offset(FULL, s)
                fb = arith.cast(b, full_barv, int32)
                s_offset = arith.muli(b, s, stage_bytes, index)
                dst_base = arith.addi(b, sm, s_offset, index)
                dst = arith.cast(b, dst_base, int32)
                fb_ptr = b.shared(fb)
                full0 = nvvm.mapa(b, fb_ptr, leader)

                def emit_mbarrier_arrive_expect_tx():
                    fb_ptr = b.shared(fb)
                    nvvm.mbarrier_arrive_expect_tx(b, fb_ptr, thread_x_bytes)

                b.if_(is_leader, emit_mbarrier_arrive_expect_tx)
                kb_offset = arith.muli(b, kb, bk, index)
                kc = arith.cast(b, kb_offset, int32)
                leader_barrier = llvm.addrspacecast(b, full0, nvvm.SHARED_CLUSTER, SHARED_PTR)
                b.tma_load(dst, ta64, leader_barrier, [kc, row_a], group=nvvm.CTAGroup.CTA_2)
                dst_index = arith.addi(b, dst, a_bytes, int32)
                # Row-major TF32 B is tiled as [N/32, K, 32] without a transpose kernel.
                coords_b = [b.i32(0), kc, arith.shrui(b, row_b, 5, int32)] if tf32 else [kc, row_b]
                if multicast_b:
                    b.if_(first_pair, lambda: b.tma_load(dst_index, tbs, leader_barrier, coords_b,
                                                         group=nvvm.CTAGroup.CTA_2, multicast_mask=b_mask))
                else:
                    b.tma_load(dst_index, tbs, leader_barrier, coords_b, group=nvvm.CTAGroup.CTA_2)

            emit_k_pipeline(it, load_k_block)

        b.for_(c0, n_it, c1, load_operand_tile)

    b.if_(arith.cmpi(b, ICmp.EQ, thread_x, c0, index), load_operand_tiles)

    # ---------------------------------------------------------------- warp 1, lane 0 of the leader CTA: MMA issuer
    idesc = mma_f32_descriptor(2 * BM, BN, tf32=tf32)
    if blk:       # block scaled: bit 23 = UE8M0, bits 4..5 b_sf_id and 29..30 a_sf_id (the byte of the scale words) are added per k-block
        idesc = ((BN >> 3) << 17) | (1 << 23) | (((2 * BM) >> 4) << 24)
    hi = K_MAJOR_LAYOUT
    hi_b = TF32_MN_MAJOR_LAYOUT if tf32 else hi
    idesc_h = idesc - ((BN >> 3) << 17) + ((128 >> 3) << 17)       # N = 128: the half tiles of the tail wave

    def compute_output_tile(it):
        if split:
            it_uge_nfull = arith.cmpi(b, ICmp.UGE, it, nfull, index)
            idesc_v = sel(it_uge_nfull, b.i32(idesc_h), b.i32(idesc), int32)
        else:
            idesc_v = b.i32(idesc)
        acc = arith.remui(b, it, acc_stages, index)
        if not private_slots:
            wait_for_slot_reuse(TEMPTY, acc, it, acc_stages)
        nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC)
        acc_offset = arith.muli(b, acc, BN, index)
        acc_i32 = arith.cast(b, acc_offset, int32)
        d = arith.addi(b, tmem, acc_i32, int32)

        def compute_k_block(kb, s, phase):
            if blk:
                gkb = arith.addi(b, arith.muli(b, it, nk, index), kb, index)
                grp = arith.divui(b, gkb, 4, index)
                gs = arith.remui(b, grp, nsg, index)
                # the first group of the kernel (the producer waits for the others, see above)

                def emit_wait():
                    sffull_barv = stage_barrier_offset(SFFULL, gs)
                    grp_div_nsg = arith.divui(b, grp, nsg, index)
                    grp_parity = parity(grp_div_nsg)
                    return wait_for_phase(sffull_barv, grp_parity)

                b.if_(arith.cmpi(b, ICmp.EQ, gkb, c0, index), emit_wait)
            full_barv = stage_barrier_offset(FULL, s)
            wait_for_phase(full_barv, parity(phase))
            if blk:
                sfa_t_const = b.index(acc_stages * BN)
                gs_offset = arith.muli(b, gs, sfw, index)
                sfa_t_base = arith.addi(b, sfa_t_const, gs_offset, index)
                gs_i32 = arith.cast(b, sfa_t_base, int32)
                sfa_t = arith.addi(b, tmem, gs_i32, int32)
                sfb_t = arith.addi(b, sfa_t, 4, int32)
                gkb_mod_4 = arith.remui(b, gkb, 4, index)
                sfid = arith.cast(b, gkb_mod_4, int32)
                sfid_offset = arith.muli(b, sfid, 1 << 4 | 1 << 29, int32)
                idesc_k = arith.addi(b, idesc_v, sfid_offset, int32)
            nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC)
            s_offset = arith.muli(b, s, stage_bytes, index)
            sa_ = arith.cast(b, arith.addi(b, sm, s_offset, index), int64)
            sb_ = arith.addi(b, sa_, a_bytes, int64)
            first = arith.cmpi(b, ICmp.EQ, kb, c0, index)

            def mma_operand_descriptor(base, j, layout, step):
                base_masked = arith.andi(b, base, 0x3FFFF, int64)
                base_high = arith.shrui(b, base_masked, 4, int64)
                hi_bits = arith.ori(b, base_high, layout, int64)
                return arith.addi(b, hi_bits, j * step, int64)

            for j in range(BKB // 32):
                da = mma_operand_descriptor(sa_, j, hi, 2)
                db = mma_operand_descriptor(sb_, j, hi_b, 64 if tf32 else 2)
                en = arith.xori(b, first, b.const(1, int1), int1) if j == 0 else b.const(1, int1)
                if blk:
                    d_ptr = tmem_ptr_from_column(b, d)
                    sfa_t_ptr = tmem_ptr_from_column(b, sfa_t)
                    sfb_t_ptr = tmem_ptr_from_column(b, sfb_t)
                    nvvm.tcgen05_mma_block_scale(b, d_ptr, da, db, idesc_k, en, sfa_t_ptr, sfb_t_ptr, nvvm.Tcgen05MMAKind.MXF8F6F4,
                                                 nvvm.CTAGroup.CTA_2)
                else:
                    d_ptr = tmem_ptr_from_column(b, d)
                    nvvm.tcgen05_mma(b, d_ptr, da, db, idesc_v, en, nvvm.Tcgen05MMAKind.TF32 if tf32 else nvvm.Tcgen05MMAKind.F8F6F4,
                                     nvvm.CTAGroup.CTA_2)
            empty_barv = stage_barrier_offset(EMPTY, s)
            empty_i32 = arith.cast(b, empty_barv, int32)
            empty_ptr = b.shared(empty_i32)
            nvvm.tcgen05_commit(b, empty_ptr, multicast_mask=b.const(15 if multicast_b else 3, int16), group=nvvm.CTAGroup.CTA_2)

        emit_k_pipeline(it, compute_k_block)
        tfull_barv = stage_barrier_offset(TFULL, acc)
        tfull_i32 = arith.cast(b, tfull_barv, int32)
        tfull_ptr = b.shared(tfull_i32)
        nvvm.tcgen05_commit(b, tfull_ptr, multicast_mask=pair_mask, group=nvvm.CTAGroup.CTA_2)

    thread_x_eq_32 = arith.cmpi(b, ICmp.EQ, thread_x, 32, index)
    b.if_(arith.all_of(b, [thread_x_eq_32, is_leader]), lambda: b.for_(c0, n_it, c1, compute_output_tile))

    # ---------------------------------------------------------------- warps 4..7: epilogue
    def write_output_tiles():
        q = arith.andi(b, warp, 3, index)
        q_offset = arith.muli(b, q, 32, index)
        row = arith.addi(b, q_offset, lane, index)
        et0 = arith.cmpi(b, ICmp.EQ, thread_x, 128, index)                                  # first thread of the epilogue warpgroup: issues the TMA stores

        b.if_(et0, lambda: prefetch_tensor_maps(b, c64))
        row7 = arith.andi(b, row, 7, index)
        tensor_scale = None
        if scaled == "tensor":
            sa64_ptr = b.global_ptr(sa64)
            sa = b.ld(sa64_ptr, int32, alignment=4, invariant=True)
            sb64_ptr = b.global_ptr(sb64)
            sb = b.ld(sb64_ptr, int32, alignment=4, invariant=True)
            sa_as_float = as_float(b, sa)
            sb_as_float = as_float(b, sb)
            tensor_scale = arith.mulf(b, sa_as_float, sb_as_float, float32)

        def write_output_tile(it):
            tm, tn, half, is_h = tile_coords(it)
            n0 = tile_start_col(tn, half)
            # A split schedule without a full wave only visits 128-column half tiles.
            half_only = split and nfull == 0
            mixed_tiles = split and not half_only
            if mixed_tiles:
                nch_v = sel(is_h, b.index(half_chunks), b.index(BN // chunk_cols))
            acc = arith.remui(b, it, acc_stages, index)
            tfull_barv = stage_barrier_offset(TFULL, acc)
            it_div_acc_stages = arith.divui(b, it, acc_stages, index)
            it_parity = parity(it_div_acc_stages)
            # The row scale is independent of the MMA result. Overlap its load with the wait.
            scale = tensor_scale
            if scaled == "row":      # scale_a[row] for this thread's row, scale_b[n] per 32-column chunk below
                tile_row = cta_start_row(tm)
                grow = arith.addi(b, tile_row, row, index)
                grow_offset = arith.muli(b, grow, 4, index)
                row_bytes = arith.cast(b, grow_offset, int64)
                sa_addr = arith.addi(b, sa64, row_bytes, int64)
                sa_addr_ptr = b.global_ptr(sa_addr)
                scale = b.ld(sa_addr_ptr, float32, alignment=4, invariant=True)
                n0_offset = arith.muli(b, n0, 4, index)
                col_bytes = arith.cast(b, n0_offset, int64)
                sb_base = arith.addi(b, sb64, col_bytes, int64)
            wait_for_phase(tfull_barv, it_parity)
            nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC)
            acc_offset = arith.muli(b, acc, BN, index)
            acc_i32 = arith.cast(b, acc_offset, int32)
            taddr_base = arith.addi(b, tmem, acc_i32, int32)
            q_offset = arith.muli(b, q, 32, index)
            q_shifted = arith.shli(b, q_offset, 16, index)
            q_i32 = arith.cast(b, q_shifted, int32)
            taddr = arith.addi(b, taddr_base, q_i32, int32)
            nch = BN // chunk_cols
            tail32 = BN % 64 == 32       # the last chunk has 32 columns: stored with the 32 column, 64 B swizzle map
            nchunks = half_chunks if half_only else nch + tail32

            def release_accumulator():
                nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.BEFORE_THREAD_SYNC)
                tempty_barv = stage_barrier_offset(TEMPTY, acc)
                tempty_i32 = arith.cast(b, tempty_barv, int32)
                tempty_ptr = b.shared(tempty_i32)
                te = nvvm.mapa(b, tempty_ptr, leader)
                nvvm.mbarrier_arrive(b, te, nvvm.SHARED_CLUSTER, result_type=None)

            def write_output_chunk(h):
                ncc = 1 if tf32 or (tail32 and h == nch) else 2
                chunks = load_accumulator_chunks(b, taddr, h * chunk_cols, ncc)
                if not private_slots and mixed_tiles and h >= 1:      # release the accumulator after the last chunk of this tile
                    h_const = b.index(h)
                    nch_v_minus_c1 = arith.subi(b, nch_v, c1, index)
                    b.if_(arith.cmpi(b, ICmp.EQ, h_const, nch_v_minus_c1, index), release_accumulator)
                elif not private_slots and not mixed_tiles and h == nchunks - 1:
                    release_accumulator()
                cbuf = arith.addi(b, cbuf0, (h & 1) * 16384, index)
                wait_output_buffer(b, et0)
                for cc in range(ncc):
                    vals = accumulator_words(b, chunks[cc])
                    if tf32:
                        # TMA clips the store, but pointwise operands use ordinary
                        # loads. Redirect entirely clipped 32-column chunks to
                        # the last valid group without changing the store index.
                        first_col = n0
                        if writer and N % BN and (split or (h + 1) * chunk_cols > N % BN):
                            limit = N - (h + 1) * chunk_cols
                            first_col = arith.minui(b, n0, b.index(limit), index)
                        stage_tf32_output(b, writer, vals, cbuf, row, cta_start_row(tm), first_col, h * chunk_cols)
                        continue
                    sbv = []
                    if scaled == "row":
                        for g in range(8):
                            addr = arith.addi(b, sb_base, (h * chunk_cols + cc * 32 + g * 4) * 4, int64)
                            if N % BN:
                                amax = arith.addi(b, sb64, (N - 4) * 4, int64)          # columns beyond N: any valid address, the store is clipped
                                addr = arith.minui(b, addr, amax, int64)
                            addr_ptr = b.global_ptr(addr)
                            rr = b.ld(addr_ptr, int32x4, alignment=16, invariant=True)
                            sbv += [llvm.extractelement(b, rr, b.i32(j), int32x4) for j in range(4)]
                    for qq in range(4):
                        offset = qq * 8
                        pk = pack_bf16_accumulators(b, vals[offset:offset + 8], scale, sbv[offset:offset + 8])
                        # row-major 128 B per row, 16 byte chunk (cc * 4 + qq) stored at chunk ^ (row % 8): the layout of the 128 B swizzled TMA box
                        if ncc == 1:         # 32 columns: 64 B rows, chunk qq stored at qq ^ ((row / 2) % 4) (64 B swizzle)
                            qq_const = b.index(qq)
                            row_high = arith.shrui(b, row, c1, index)
                            row_masked = arith.andi(b, row_high, 3, index)
                            ch = arith.xori(b, qq_const, row_masked, index)
                            row_offset = arith.muli(b, row, 64, index)
                            dst_base = arith.addi(b, cbuf, row_offset, index)
                            ch_scaled = arith.shli(b, ch, 4, index)
                            dst_base_2 = arith.addi(b, dst_base, ch_scaled, index)
                            dst = arith.cast(b, dst_base_2, int32)
                        else:
                            ch = arith.xori(b, cc * 4 + qq, row7, index)
                            row_offset = arith.muli(b, row, 128, index)
                            dst_base = arith.addi(b, cbuf, row_offset, index)
                            ch_scaled = arith.shli(b, ch, 4, index)
                            dst_base_2 = arith.addi(b, dst_base, ch_scaled, index)
                            dst = arith.cast(b, dst_base_2, int32)
                        b.store_words(dst, pk, shared=True)

                def issue_tma_store():
                    descriptor = llvm.inttoptr(b, c32_64 if ncc == 1 and not tf32 else c64)
                    cbuf_i32 = arith.cast(b, cbuf, int32)
                    src = b.shared(cbuf_i32)
                    n0_index = arith.addi(b, n0, h * chunk_cols, index)
                    coords = [arith.cast(b, n0_index, int32), arith.cast(b, cta_start_row(tm), int32)]
                    nvvm.cp_async_bulk_tensor_global_shared_cta(b, descriptor, src, coords)

                publish_output_tile(b, et0, issue_tma_store)

            for h in range(nchunks):
                if mixed_tiles and h >= half_chunks:
                    b.if_(arith.cmpi(b, ICmp.ULT, h, nch_v, index), lambda h=h: write_output_chunk(h))
                else:
                    write_output_chunk(h)

        b.for_(c0, n_it, c1, write_output_tile)
        if not private_slots:
            b.if_(et0, lambda: nvvm.cp_async_bulk_wait_group(b, 0, read=True))

    thread_x_uge_128 = arith.cmpi(b, ICmp.UGE, thread_x, 128, index)
    thread_x_ult_256 = arith.cmpi(b, ICmp.ULT, thread_x, 256, index)
    b.if_(arith.all_of(b, [thread_x_uge_128, thread_x_ult_256]), write_output_tiles)

    # ---------------------------------------------------------------- warp 3: scale factors (block scaling)
    # per group of 4 k-blocks (one 32 bit word of every scale row): the 32 lanes read the words of this CTA's 128 rows of A (lane l: rows l, 32 + l,
    # 64 + l, 96 + l, which is the [lane][column] layout of tcgen05.cp 32x128b) and of the BN / 128 blocks of B into shared memory (SF_AHEAD groups
    # early, once the copy of the group that used the buffer before has completed), wait until the MMAs that used the tensor memory slot are done,
    # tcgen05.cp the words of both CTAs into tensor memory (one cta_group::2 copy issued by the leader), signal both CTAs
    if blk:
        def load_block_scales():
            lane0 = arith.cmpi(b, ICmp.EQ, lane, c0, index)
            total_g = arith.muli(b, n_it, ngrp, index)

            def prefetch_scale_group(h):
                wait_for_slot_reuse(SFFULL, arith.remui(b, h, nsg, index), h, nsg)        # the copy of the group that used this buffer before has completed
                load_scale_words(h)

            def stage_scale_group(g):
                gs = arith.remui(b, g, nsg, index)
                wait_for_slot_reuse(SFEMPTY, gs, g, nsg)
                gs_offset = arith.muli(b, gs, sf_smem, index)
                buf = arith.addi(b, sfbuf0, gs_offset, index)

                def signal_scales_ready():
                    sfrdy_barv = stage_barrier_offset(SFRDY, gs)
                    sfrdy_i32 = arith.cast(b, sfrdy_barv, int32)
                    sfrdy_ptr = b.shared(sfrdy_i32)
                    rdy = nvvm.mapa(b, sfrdy_ptr, b.i32(0))      # both CTAs report to the leader
                    nvvm.mbarrier_arrive(b, rdy, nvvm.SHARED_CLUSTER, result_type=None)

                def copy_scales_to_tmem():
                    sfrdy_barv = stage_barrier_offset(SFRDY, gs)
                    g_div_nsg = arith.divui(b, g, nsg, index)
                    g_parity = parity(g_div_nsg)
                    wait_for_phase(sfrdy_barv, g_parity)
                    nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC)
                    tbase_const = b.index(acc_stages * BN)
                    gs_offset = arith.muli(b, gs, sfw, index)
                    tbase_base = arith.addi(b, tbase_const, gs_offset, index)
                    gs_i32 = arith.cast(b, tbase_base, int32)
                    tbase = arith.addi(b, tmem, gs_i32, int32)

                    def scale_descriptor(a_):
                        a_masked = arith.andi(b, arith.cast(b, a_, int64), 0x3FFFF, int64)
                        a_high = arith.shrui(b, a_masked, 4, int64)
                        return arith.ori(b, a_high, 1 << 16 | 128 >> 4 << 32 | 1 << 46, int64)

                    for j in range(1 + nsb):             # SFA (4 columns), then SFB in blocks of 4 columns
                        tbase_index = arith.addi(b, tbase, 4 * j, int32)
                        dst = tmem_ptr_from_column(b, tbase_index)
                        src = scale_descriptor(arith.addi(b, buf, 512 * j, index))
                        nvvm.tcgen05_cp(b, dst, src, nvvm.Tcgen05CpShape.SHAPE_32X128B, group=nvvm.CTAGroup.CTA_2,
                                        multicast=nvvm.Tcgen05CpMulticast.WARPX4)
                    sffull_barv = stage_barrier_offset(SFFULL, gs)
                    sffull_i32 = arith.cast(b, sffull_barv, int32)
                    sffull_ptr = b.shared(sffull_i32)
                    nvvm.tcgen05_commit(b, sffull_ptr, multicast_mask=b.const(3, int16), group=nvvm.CTAGroup.CTA_2)

                b.if_(lane0, signal_scales_ready)
                b.if_(arith.all_of(b, [is_leader, lane0]), copy_scales_to_tmem)
                nvvm.bar_warp_sync(b, b.i32(-1))
                hn = arith.addi(b, g, ahead, index)
                b.if_(arith.cmpi(b, ICmp.ULT, hn, total_g, index), lambda: prefetch_scale_group(hn))

            b.for_(c0, total_g, c1, stage_scale_group)

        b.if_(is_warp3, load_block_scales)
    # ---------------------------------------------------------------- teardown
    nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.BEFORE_THREAD_SYNC)
    nvvm.bar_warp_sync(b, b.i32(-1))
    if private_slots:
        nvvm.cluster_arrive_relaxed(b, aligned=True)
    else:
        nvvm.cluster_arrive(b, aligned=True)
    nvvm.cluster_wait(b, aligned=True)
    gpu.barrier(b)

    b.if_(is_warp2, lambda: deallocate_tmem(b, tmem, tmem_cols, nvvm.CTAGroup.CTA_2))
    if private_slots:
        # The TMA stores only read local shared memory, independent of TMEM.
        issuer = arith.cmpi(b, ICmp.EQ, thread_x, 128, index)
        b.if_(issuer, lambda: nvvm.cp_async_bulk_wait_group(b, 0, read=True))
    cluster = (4 if multicast_b else 2, 1, 1)
    return name, b.func(name, cluster=cluster, max_threads=nthreads if blk else None), grid, (nthreads, 1, 1), smem
