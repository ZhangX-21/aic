"""SM100 WoA with SfAtom scales, ascending K and a single BF16 rounding."""
from aic.core.codegen.dtypes import (
    GENERIC_PTR, GLOBAL_PTR, SHARED_PTR, bfloat16, float32, int1, int32, int64,
)
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.nvgpu.common.memory import byte_offset
from aic.core.codegen.nvgpu.sm100.hca.ring import Ring
from aic.core.codegen.nvgpu.sm100.tcgen05_gemm_ops import tmem_ptr_from_column
from aic.core.dialects import arith, nvvm
from aic.core.dialects.arith import ICmp

SDESC_HI = (1 << 16) | ((128 >> 4) << 32) | (1 << 46)
IDESC = ((16 >> 3) << 17) | (1 << 23) | ((128 >> 4) << 24)
SFID = (1 << 4) | (1 << 29)
TMAP = GENERIC_PTR               # the tensor map argument (by value in parameter space, see tensor_map_param)


def gen_woa_kernel(plan, name="hca_woa"):
    p = plan.problem
    B, N, K, T = p.groups, p.n, p.k, p.tokens
    KS, NSF = plan.ring.slots_per_stage, plan.scales
    slot = plan.slot
    slot_bytes = slot.size
    COLS = plan.columns
    MT = N // 128
    NKB = K // 128
    b = KernelBuilder([GLOBAL_PTR] * 4 + [TMAP])
    WSF, ACT, ASF, OUT, TM = b.args
    i32 = b.i32
    ring = Ring(b, plan.ring)
    sh = ring.sh
    thread_id = ring.thread_x
    lane = ring.lane
    block_x = b.read_block_x()
    g = arith.divui(b, block_x, MT, int32)
    g_offset = arith.muli(b, g, N, int32)
    g_offset_2 = arith.muli(b, g, MT, int32)
    pid_delta = arith.subi(b, block_x, g_offset_2, int32)
    pid_shifted = arith.shli(b, pid_delta, 7, int32)
    row0 = arith.addi(b, g_offset, pid_shifted, int32)

    def zero():                    # the parts of the slots the loads never write: B rows >= T, the SFB lanes >= T and the unused SFB columns
        ring.zero_rows(T, slot.activation)

        def emit_zero4():
            thread_id_scaled = arith.shli(b, thread_id, 4, int32)
            return ring.zero4(arith.addi(b, thread_id_scaled, slot.activation_scale, int32))

        b.if_(ring.warp0, emit_zero4)
    ring.setup(COLS, zero)

    # Warp 2 is idle during the K loop. Issue the first weight tiles
    # after setup so that descriptor traffic cannot delay the CTA barrier.
    active = arith.cmpi(b, ICmp.EQ, ring.wid, 2, int32)
    early = arith.cmpi(b, ICmp.ULT, lane, plan.prefetch, int32)

    def warm():
        k = arith.muli(b, lane, 128, int32)
        nvvm.cp_async_bulk_tensor_prefetch(b, TM, [k, row0])

    b.if_(arith.andi(b, active, early, int1), warm)

    def weights():
        def load(gi, full, so):
            k0 = arith.muli(b, gi, KS * 128, int32)
            nvvm.mbarrier_arrive_expect_tx(b, full, i32(KS * slot.activation))
            for j in range(KS):
                so_index = arith.addi(b, so, j * slot_bytes, int32)
                so_ptr = sh(so_index)
                k0_index = arith.addi(b, k0, j * 128, int32)
                nvvm.cp_async_bulk_tensor_shared_cluster_global(b, so_ptr, TM, full, [k0_index, row0], cta_only=True, dst_type=SHARED_PTR)
        return load

    def activations():
        br = arith.shrui(b, lane, 3, int32)
        bc = arith.andi(b, lane, 7, int32)
        g_offset = arith.muli(b, g, T, int32)
        src_base = arith.addi(b, g_offset, br, int32)
        g_i64 = byte_offset(b, src_base, p.stride)
        bc_i64 = byte_offset(b, bc, 16)
        src_base_2 = arith.addi(b, g_i64, bc_i64, int64)
        src = b.gep(ACT, src_base_2)
        rows = []
        for i in range((T + 3) // 4):
            r = arith.addi(b, br, 4 * i, int32)
            rows.append((arith.cmpi(b, ICmp.ULT, r, T, int32), ring.swizzled(r, bc, slot.activation)))
        row0_high = arith.shrui(b, row0, 7, int32)
        row0_offset = arith.muli(b, row0_high, NKB * 512, int32)
        lane_scaled = arith.shli(b, lane, 4, int32)
        sfa_src_base = arith.addi(b, row0_offset, lane_scaled, int32)
        row0_i64 = arith.cast(b, sfa_src_base, int64)
        sfa_src = b.gep(WSF, row0_i64)
        g_offset = arith.muli(b, g, T, int32)
        srow = arith.addi(b, g_offset, lane, int32)
        # At most 2 * 16 valid rows, all in the first SfAtom quarter.
        soff = arith.shli(b, srow, 4, int32)
        soff_i64 = arith.cast(b, soff, int64)
        sfb_src = b.gep(ASF, soff_i64)
        lane_scaled = arith.shli(b, lane, 4, int32)
        sfa_dst = arith.addi(b, lane_scaled, slot.weight_scale, int32)
        sfb_dst = arith.addi(b, lane_scaled, slot.activation_scale, int32)
        has_sfb = arith.cmpi(b, ICmp.ULT, lane, T, int32)

        def cp(dst, so, j, source, size, cache=nvvm.LoadCacheModifierKind.CG):
            cp_base = arith.addi(b, dst, so, int32)
            cp_base_2 = arith.addi(b, cp_base, j * slot_bytes, int32)
            dst_ptr = sh(cp_base_2)
            return nvvm.cp_async_shared_global(b, dst_ptr, source, size, cache)

        def copy(gc, so):
            gc_i64 = byte_offset(b, gc, KS * 128)
            gb = b.gep(src, gc_i64)
            gs = byte_offset(b, gc, KS * 512)
            sfa = b.gep(sfa_src, gs)
            sfb = b.gep(sfb_src, gs)
            for i, (valid, row) in enumerate(rows):
                def copy_row(i=i, row=row):
                    for j in range(KS):
                        cp(row, so, j, b.gep(gb, 4 * i * p.stride + 128 * j), 16)

                b.if_(valid, copy_row)
            for j in range(KS):
                cp(sfa_dst, so, j, b.gep(sfa, 512 * j), 16)

            def copy_scales():
                for j in range(KS):
                    cp(sfb_dst, so, j, b.gep(sfb, 512 * j), 4, nvvm.LoadCacheModifierKind.CA)

            b.if_(has_sfb, copy_scales)
        return copy

    def mmas():
        da = ring.desc(slot.weight)
        db = ring.desc(slot.activation)
        sda = ring.desc(slot.weight_scale, SDESC_HI)
        sdb = ring.desc(slot.activation_scale, SDESC_HI)
        add = lambda x, y: arith.addi(b, x, b.i64(y) if isinstance(y, int) else y, int64)

        def issue(ck, so, first):
            blocks = []
            for j in range(KS):      # the scale copies of the whole stage first (NSF >= KS distinct TMEM sets), then its MMAs, so a copy's latency hides behind the MMAs before it
                a0 = add(so, j * slot_bytes // 16)
                ck_offset = arith.muli(b, ck, KS, int32)
                tsa_base = arith.addi(b, ck_offset, j, int32)
                ck_masked = arith.andi(b, tsa_base, NSF - 1, int32)
                ck_scaled = arith.shli(b, ck_masked, 3, int32)
                tsa_base_2 = arith.addi(b, ck_scaled, ring.tmem, int32)
                tsa = arith.addi(b, tsa_base_2, 16, int32)
                tsb = arith.addi(b, tsa, 4, int32)
                tsa_ptr = tmem_ptr_from_column(b, tsa)
                a0_add = add(a0, sda)
                nvvm.tcgen05_cp(b, tsa_ptr, a0_add, nvvm.Tcgen05CpShape.SHAPE_32X128B, group=nvvm.CTAGroup.CTA_1,
                                multicast=nvvm.Tcgen05CpMulticast.WARPX4)
                tsb_ptr = tmem_ptr_from_column(b, tsb)
                a0_add = add(a0, sdb)
                nvvm.tcgen05_cp(b, tsb_ptr, a0_add, nvvm.Tcgen05CpShape.SHAPE_32X128B, group=nvvm.CTAGroup.CTA_1,
                                multicast=nvvm.Tcgen05CpMulticast.WARPX4)
                blocks.append((a0, tsa, tsb))
            for j, (a0, tsa, tsb) in enumerate(blocks):
                for jj in range(4):
                    step = add(a0, jj * 2)
                    tmem_ptr = tmem_ptr_from_column(b, ring.tmem)
                    step_add = add(step, da)
                    step_add_2 = add(step, db)
                    value_const = i32(IDESC + jj * SFID)
                    value_items = first if j == jj == 0 else b.const(1, int1)
                    tsa_ptr = tmem_ptr_from_column(b, tsa)
                    tsb_ptr = tmem_ptr_from_column(b, tsb)
                    nvvm.tcgen05_mma_block_scale(b, tmem_ptr, step_add, step_add_2, value_const, value_items, tsa_ptr, tsb_ptr,
                                                 nvvm.Tcgen05MMAKind.MXF8F6F4,
                                                 nvvm.CTAGroup.CTA_1, block_scale=nvvm.Tcgen05MMABlockScale.BLOCK32)
        return issue
    ring.run(mmas, weights, activations)
    acc = ring.accumulators(T)
    wid_scaled = arith.shli(b, ring.wid, 5, int32)
    col_base = arith.addi(b, lane, wid_scaled, int32)
    col = arith.addi(b, col_base, row0, int32)
    col_i64 = byte_offset(b, col, 2)
    out = b.gep(OUT, col_i64)
    for j in range(T):
        acc_bf16 = arith.truncf(b, acc[j], float32, bfloat16)
        b.st(acc_bf16, out, bfloat16, offset=j * B * N * 2, alignment=2)
    ring.free(COLS)
    return name, b.func(name, max_threads=plan.threads)
