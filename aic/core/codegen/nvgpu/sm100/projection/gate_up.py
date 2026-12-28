"""SM100 low-latency MXFP8 projections for 1 to 8 decode tokens.

A producer warp loads weight tiles with TMA. Each pair of consumer warps
handles 16 output rows per K split using mma.sync.m16n8k32. Scale both
operands per 32 features and accumulate in FP32. One epilogue warp per
eight output rows reduces the partial sums in order before BF16 storage.
"""

from aic.core.codegen.dtypes import (
    F32X4_STRUCT, GENERIC_PTR, GLOBAL_PTR, SHARED_PTR, float32, float32x2, index, int1, int16x2,
    int32, int32x4, int64, int8,
)
from aic.core.codegen.nvgpu.common.intrinsics import bf16x2, ceil_ftz, ftz_max, ftz_min, sigmoid_rn
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from ..communication.multicast import increment_counter
from .down_ar import reduce_down_row
from aic.problems.projection import GateProjection, OutputProjection
from aic.problems.hca.projection import QUpProblem
from aic.problems.mla.projection import MlaProjectionProblem, TailGateProblem, TailOutputProblem
from aic.problems.mlp.projection import DownAllReduceProblem, DownProblem
from aic.core.codegen.nvgpu.sm100.projection.lowering import ACC_STAGES, ATOM, KG, PHASE_BLOCKS, SFB_STAGES, SG
from aic.core.codegen.packing import bf16_halves, pack_pair, round_bf16
from aic.core.dialects import arith, gpu, llvm, math, nvvm
from aic.core.dialects.arith import ICmp
from aic.core.errors import PolyUnsupported


def emit_projection(plan, *, prep=None, q_eps=1e-6, kv_eps=1e-6, k_role=None, qnorm_quant=None):
    M, N, K = plan.problem.rows, plan.problem.outputs, plan.problem.features
    quant_in = plan.problem.quant_in
    grid = plan.blocks
    STAGES = plan.schedule.stages
    name = "down_mxfp8" if isinstance(plan.problem, DownProblem) else "gate_up_mxfp8"
    if isinstance(plan.problem, QUpProblem):
        name = "q_up_mxfp8"
    if isinstance(plan.problem, MlaProjectionProblem):
        name = f"mla_{plan.problem.role}_mxfp8"
        if plan.schedule.rolled:
            name += "_rolled"
    BN, WK = plan.schedule.tile_rows, plan.schedule.split_k
    WN = BN // 8
    THREADS = plan.threads
    p = plan.shared
    kb = p["kb"]
    pitch = p["pitch"]
    sb = kb // WK  # K blocks per split
    nph = plan.phases
    nt = N // BN  # tiles

    fused = isinstance(plan.problem, DownAllReduceProblem)
    if fused:
        name = "down_allreduce_mxfp8"
    extra = [GLOBAL_PTR] + [int64] * (plan.problem.world + 1) if fused else []
    gated = isinstance(plan.problem, OutputProjection)
    if gated:
        name = "mla_tail_output" if isinstance(plan.problem, TailOutputProblem) else "wob_mxfp8"
        extra = [GLOBAL_PTR]
    elif isinstance(plan.problem, GateProjection):
        name = "mla_tail_gate" if isinstance(plan.problem, TailGateProblem) else "gate_sigmoid_mxfp8"
    if prep is not None:
        if not callable(k_role) or not callable(qnorm_quant):
            raise PolyUnsupported("fused Q Up requires both preparation emitters")
        if not isinstance(plan.problem, QUpProblem) or prep.tokens != M or prep.hidden != K:
            raise PolyUnsupported("Q normalization requires a matching Q Up projection")
        name = "qnorm_up"
        quant_in = True
        extra = [GLOBAL_PTR] * 8
    b = KernelBuilder([GLOBAL_PTR, GLOBAL_PTR, *extra, GENERIC_PTR])
    output, scales, *auxiliary, maps = b.args
    comm = (auxiliary[0], auxiliary[1:-1], auxiliary[-1]) if fused else ()
    if gated:
        gate_addr = b.ptr_to_i64(auxiliary[0])
    c0 = b.index(0)
    c1 = b.index(1)
    thread_x = b.thread_x_index()
    block_x = b.block_x_index()
    sm = b.smem_base(p["total"], alignment=ATOM)
    off = lambda o: arith.addi(b, sm, o, index)

    def bar(base, i=None):
        if i is None:
            bar_choice = arith.addi(b, sm, b.index(p['bars_off'] + 8 * base), index)
        else:
            sm_index = arith.addi(b, sm, b.index(p['bars_off'] + 8 * base), index)
            i_offset = arith.muli(b, i, 8, index)
            bar_choice = arith.addi(b, sm_index, i_offset, index)
        return bar_choice

    AND = lambda x, y: arith.andi(b, x, y, int1)
    sel = lambda cond, x, y, ty=index: arith.select(b, cond, x, y, ty)
    tm = llvm.ptrtoint(b, maps, GENERIC_PTR, int64)
    tmap = [tm] + [arith.addi(b, tm, 128 * i, int64) for i in (1, 2)]
    d64 = b.ptr_to_i64(output)
    sa64 = b.ptr_to_i64(scales)
    if prep is not None:
        qw, qo, sfo, *kv_args = auxiliary
        shared = b.shared_index(sm)
        cta = arith.cast(b, block_x, int32)
        tid = arith.cast(b, thread_x, int32)

        def write_keys():
            b.if_(arith.cmpi(b, ICmp.UGE, tid, 256, int32), lambda: nvvm.exit(b))
            k_role(b, [scales, *kv_args], prep, kv_eps, cta, tid, shared, named=True)
            nvvm.exit(b)

        nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)
        b.if_(arith.cmpi(b, ICmp.ULT, cta, M, int32), write_keys)
        block_x = arith.subi(b, block_x, M, index)
    warp = arith.shrui(b, thread_x, 5, index)
    lane = arith.andi(b, thread_x, 31, index)

    def wait(addr, par):
        addr_ptr = b.shared_index(addr)
        return b.wait_parity(addr_ptr, par)

    def arrive(addr):
        addr_ptr = b.shared_index(addr)
        nvvm.mbarrier_arrive(b, addr_ptr)

    def expect(addr, nbytes):
        addr_ptr = b.shared_index(addr)
        nvvm.mbarrier_arrive_expect_tx(b, addr_ptr, nbytes)

    def par(n):
        n_masked = arith.andi(b, n, c1, index)
        return arith.cast(b, n_masked, int32)                  # parity of a phase counter

    def par_inv(n):
        n_xor = arith.xori(b, n, c1, index)
        c1_masked = arith.andi(b, n_xor, c1, index)
        return arith.cast(b, c1_masked, int32)

    on_lane0 = lambda body: b.if_(arith.cmpi(b, ICmp.EQ, lane, c0, index), body)

    # --- barrier initialisation: the 32 lanes of warp 0 initialise one barrier each per round (HALOps does the same), then everybody syncs
    groups = (("a_full", 1, kb), ("sfa_full", 1, 1), ("sfb_full", 1, SFB_STAGES), ("sfb_empty", WN * WK, SFB_STAGES), ("b_full", 1, WK * STAGES),
              ("b_empty", WN * WK, STAGES), ("acc_full", 2 * WK, ACC_STAGES * WN), ("acc_empty", 1, ACC_STAGES * WN))

    def init_barriers():
        for rnd in range(-(-p["nbar"] // 32)):
            bi = arith.addi(b, thread_x, 32 * rnd, index)
            cnt = b.i32(1)
            for base, c, n in groups:                     # arrival count of barrier bi: the group it belongs to
                if c != 1:
                    bi_uge_p = arith.cmpi(b, ICmp.UGE, bi, p[base], index)
                    bi_ult_limit = arith.cmpi(b, ICmp.ULT, bi, p[base] + n, index)
                    inside = AND(bi_uge_p, bi_ult_limit)
                    cnt = sel(inside, b.i32(c), cnt, int32)
            p_off = off(p['bars_off'])
            bi_offset = arith.muli(b, bi, 8, index)
            addr_base = arith.addi(b, p_off, bi_offset, index)
            addr = b.shared_index(addr_base)
            b.if_(arith.cmpi(b, ICmp.ULT, bi, b.index(p["nbar"]), index), lambda: nvvm.mbarrier_init(b, addr, cnt))
        nvvm.fence_mbarrier_init(b)

    b.if_(arith.cmpi(b, ICmp.ULT, thread_x, 32, index), init_barriers)
    gpu.barrier(b)
    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)
    # tiles of this CTA: tile = bx + it * grid, it < n_it
    nt_minus_bx = arith.subi(b, nt, block_x, index)
    n_it_base = arith.addi(b, nt_minus_bx, grid - 1, index)
    n_it = arith.divui(b, n_it_base, grid, index)

    def tiles(body):
        if nt == grid:
            body(c0)
        else:
            b.for_(c0, n_it, c1, body)

    rolled = plan.schedule.rolled

    def phases(body, carried=(), *, loop=False):
        # Keep the producer unrolled so it can issue independent TMA loads early.
        if loop:
            def step(pb, *values):
                def offset(mul, add):
                    return arith.addi(b, arith.muli(b, pb, mul, index), add, index)
                return body(pb, offset, *values)

            # Prevent constant-trip-count unrolling of the consumer.
            limit = arith.cast(b, b.opaque(b.i32(nph)), index)
            return b.for_(c0, limit, c1, step, [(v, float32) for v in carried])
        for pb in range(nph):
            carried = body(pb, lambda mul, add, pb=pb: b.index(pb * mul + add), *carried)
        return carried

    def emit_quant():
        """h [M, K] bf16 (the output of the previous kernel) -> e4m3 codes in the swizzled resident A tiles and UE8M0 scales in sfa, bit for bit the
        arithmetic of halops.group_wise_quant (mxfp8, group 32; instruction sequence of mx_quant.cuh::quant_e4m3_group under --use_fast_math). All threads
        take part after `griddepcontrol.wait`; the weights of the tile are already in flight (the producer issued them before). The producer warp does not
        take part: with more than one tile per CTA it has to keep refilling the weight ring, which the consumers free only after this quantization."""
        NQ = THREADS - 32                                  # threads that quantize: all but the producer warp
        thread_x_uge_limit = arith.cmpi(b, ICmp.UGE, thread_x, 32 * (WN * WK + 1), index)
        thread_x_selected = sel(thread_x_uge_limit, b.index(32), c0)
        qt = arith.subi(b, thread_x, thread_x_selected, index)      # their dense index 0 .. NQ - 1

        def body():
            nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)

            def shared_v4(addr, w4):
                addr_i32 = arith.cast(b, addr, int32)
                return b.store_words(addr_i32, w4, shared=True)

            zero_i = b.i32(0)
            n_zero = (8 - M) * kb * 8                       # rows M .. 7 of every 8-row atom are zero (TMA zero fills them in the other mode)

            def zero_chunk(idx):
                m_const = b.index(M)
                idx_group = arith.divui(b, idx, kb * 8, index)
                zr = arith.addi(b, m_const, idx_group, index)
                idx_local = arith.remui(b, idx, kb * 8, index)
                zj = arith.divui(b, idx_local, 8, index)
                zc = arith.remui(b, idx, 8, index)
                zj_offset = arith.muli(b, zj, ATOM, index)
                zaddr_base = arith.addi(b, sm, zj_offset, index)
                zr_offset = arith.muli(b, zr, 128, index)
                zc_xor = arith.xori(b, zc, zr, index)
                zc_masked = arith.andi(b, zc_xor, 7, index)
                zc_offset = arith.muli(b, zc_masked, 16, index)
                zaddr_base_2 = arith.addi(b, zr_offset, zc_offset, index)
                zaddr = arith.addi(b, zaddr_base, zaddr_base_2, index)
                shared_v4(zaddr, [zero_i] * 4)

            for r_ in range(-(-n_zero // NQ)):
                idx = arith.addi(b, qt, NQ * r_, index)
                b.if_(arith.cmpi(b, ICmp.ULT, idx, n_zero, index), lambda idx=idx: zero_chunk(idx))
            ngroups = M * kb * 4
            if prep is not None:
                qnorm_quant(b, prep, q_eps, NQ, pitch, ATOM, arith.cast(b, qt, int32),
                            shared, p["sfa_off"], p["acc_off"], arith.cast(b, block_x, int32),
                            scales, qw, qo, sfo)
                ngroups = 0

            def load_words(base):          # the 16 words (32 bf16) of a group at the i64 address base
                words = []
                for v in range(4):
                    base_index = arith.addi(b, base, 16 * v, int64)
                    base_ptr = b.global_ptr(base_index)
                    r4 = b.ld(base_ptr, int32x4, alignment=16)
                    words += [llvm.extractelement(b, r4, b.i32(q_), int32x4) for q_ in range(4)]
                return words

            def group(gid):
                qrow = arith.divui(b, gid, kb * 4, index)
                gi = arith.remui(b, gid, kb * 4, index)
                j = arith.divui(b, gi, 4, index)
                g4 = arith.remui(b, gi, 4, index)

                def elem(base):
                    qrow_offset = arith.muli(b, qrow, K, index)
                    gi_offset = arith.muli(b, gi, 32, index)
                    elem_base = arith.addi(b, qrow_offset, gi_offset, index)
                    qrow_offset_2 = arith.muli(b, elem_base, 2, index)
                    return arith.addi(b, base, arith.cast(b, qrow_offset_2, int64), int64)

                words = load_words(elem(sa64))
                if gated:
                    gates = load_words(elem(gate_addr))
                    words = [gated_pair(b, value, gate) for value, gate in zip(words, gates)]
                vals = []
                for w_ in words:
                    vals.extend(bf16_halves(b, w_))
                amax = b.f32("1.0e-10")
                for v_ in vals:
                    v_abs = math.absf(b, v_, float32)
                    amax = ftz_max(b, amax, v_abs)
                if gated:
                    # HALOps gate quantization multiplies by the rounded reciprocal of 448.
                    sc = nvvm.mulf(b, amax, b.f32("0x3B124925"), float32, rnd=nvvm.FPRoundingMode.RN, ftz=True)
                else:
                    sc = nvvm.divf(b, amax, b.f32(448.0), float32, approx=True, ftz=True)
                sc_log = nvvm.log2(b, sc, float32, ftz=True)
                sc = ceil_ftz(b, sc_log)
                sc_sum = nvvm.addf(b, sc, b.f32(127.0), float32, ftz=True)
                sc_max = ftz_max(b, sc_sum, b.f32(0.0))
                bexp = ftz_min(b, sc_max, b.f32(254.0))
                bexp_diff = nvvm.subf(b, b.f32(127.0), bexp, float32, ftz=True)
                inv = nvvm.ex2(b, bexp_diff, float32, ftz=True)
                ebyte = arith.fptoui(b, bexp, float32, int32)

                def scale_for_fp8(x):
                    x_times_inv = nvvm.mulf(b, x, inv, float32, rnd=nvvm.FPRoundingMode.RN, ftz=True)
                    # satfinite handles positive overflow. Keep max.ftz to map NaNs to -448.
                    return ftz_max(b, x_times_inv, b.f32(-448.0))

                def compute_code(lo, hi):
                    hi_scaled = scale_for_fp8(hi)
                    lo_scaled = scale_for_fp8(lo)
                    return nvvm.convert_f32x2_to_f8x2(b, hi_scaled, lo_scaled,
                                                      rnd=nvvm.FPRoundingMode.RN, sat=nvvm.SaturationMode.SATFINITE)

                codes = [compute_code(lo, hi) for lo, hi in zip(vals[::2], vals[1::2])]

                def compute_code_word(i):
                    return pack_pair(b, codes[i:i + 2], int16x2)

                code_words = [compute_code_word(i) for i in range(0, 16, 2)]
                j_offset = arith.muli(b, j, ATOM, index)
                base_base = arith.addi(b, sm, j_offset, index)
                qrow_offset = arith.muli(b, qrow, 128, index)
                base = arith.addi(b, base_base, qrow_offset, index)
                for ch in range(2):
                    g4_offset = arith.muli(b, g4, 2, index)
                    phys_base = arith.addi(b, g4_offset, ch, index)
                    qrow_xor = arith.xori(b, phys_base, qrow, index)
                    phys = arith.andi(b, qrow_xor, 7, index)
                    phys_offset = arith.muli(b, phys, 16, index)
                    shared_v4(arith.addi(b, base, phys_offset, index), code_words[4 * ch:4 * ch + 4])
                p_off = off(p['sfa_off'])
                qrow_offset = arith.muli(b, qrow, pitch, index)
                sf_addr_base = arith.addi(b, qrow_offset, j, index)
                qrow_offset_2 = arith.muli(b, sf_addr_base, 4, index)
                sf_addr_base_2 = arith.addi(b, qrow_offset_2, g4, index)
                sf_addr = arith.addi(b, p_off, sf_addr_base_2, index)
                ebyte_i8 = arith.cast(b, ebyte, int8)
                sf_addr_ptr = b.shared_index(sf_addr)
                b.st(ebyte_i8, sf_addr_ptr, int8, pointer_type=SHARED_PTR)

            for r_ in range(-(-ngroups // NQ)):
                gid = arith.addi(b, qt, NQ * r_, index)
                b.if_(arith.cmpi(b, ICmp.ULT, gid, ngroups, index), lambda gid=gid: group(gid))
            nvvm.barrier(b, barrier_id=b.i32(1), number_of_threads=b.i32(NQ))

        b.if_(arith.cmpi(b, ICmp.NE, warp, WN * WK, index), body)

    # ---------------------------------------------------------------- producer warp

    def producer():
        feeds = arith.cmpi(b, ICmp.ULT, lane, WK, index)
        lane0 = arith.cmpi(b, ICmp.EQ, lane, c0, index)

        def tile(it):
            first = arith.cmpi(b, ICmp.EQ, it, c0, index)
            it_offset = arith.muli(b, it, grid, index)
            row_b_base = arith.addi(b, block_x, it_offset, index)
            bn_offset = arith.muli(b, row_b_base, BN, index)
            row_b = arith.cast(b, bn_offset, int32)
            si = arith.remui(b, it, SFB_STAGES, index)
            p_bar = bar(p["sfb_empty"], si)
            it_div_sfb_stages = arith.divui(b, it, SFB_STAGES, index)
            wait(p_bar, par_inv(it_div_sfb_stages))

            def scales():
                expect(bar(p["sfb_full"], si), b.i32(4 * BN * pitch))
                p_off = off(p['sfb_off'])
                si_offset = arith.muli(b, si, b.index(4 * p["slot_ints"]), index)
                sfb_dst_base = arith.addi(b, p_off, si_offset, index)
                sfb_dst = arith.cast(b, sfb_dst_base, int32)
                p_bar = bar(p["sfb_full"], si)
                p_ptr = b.shared_index(p_bar)
                b.tma_load(sfb_dst, tmap[2], p_ptr, [b.i32(0), row_b])

            b.if_(lane0, scales)

            def phase(pb, pbx):
                it_offset = arith.muli(b, it, nph, index)
                g_pbx = pbx(1, 0)
                g = arith.addi(b, it_offset, g_pbx, index)
                idx = arith.remui(b, g, STAGES, index)
                rnd = arith.divui(b, g, STAGES, index)
                p_bar = bar(p["b_empty"], idx)
                wait(p_bar, par_inv(rnd))

                def weights():
                    lane_offset = arith.muli(b, lane, STAGES, index)
                    slot = arith.addi(b, lane_offset, idx, index)
                    expect(bar(p["b_full"], slot), b.i32(p["stage_bytes"]))
                    p_off = off(p['b_off'])
                    slot_offset = arith.muli(b, slot, b.index(p["stage_bytes"]), index)
                    dst = arith.addi(b, p_off, slot_offset, index)
                    lane_offset = arith.muli(b, lane, sb, index)
                    phase_blocks_pbx = pbx(PHASE_BLOCKS, 0)
                    kblk_base = arith.addi(b, lane_offset, phase_blocks_pbx, index)
                    kblk = arith.cast(b, kblk_base, int32)
                    dst_i32 = arith.cast(b, dst, int32)
                    p_bar = bar(p["b_full"], slot)
                    p_ptr = b.shared_index(p_bar)
                    b.tma_load(dst_i32, tmap[1], p_ptr, [b.i32(0), row_b, kblk])

                b.if_(feeds, weights)
                if pb == 0 and not quant_in:          # A and sfa are the outputs of the upstream kernel: wait for it here, the weights above are already in flight
                    def activation_scales():
                        nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)
                        b.if_(lane0, lambda: expect(bar(p["sfa_full"]), b.i32(((K // SG + 15) & ~15) * M)))
                        nvvm.bar_warp_sync(b, b.i32(-1))

                        def copy():
                            p_off = off(p['sfa_off'])
                            lane_offset = arith.muli(b, lane, 4 * pitch, index)
                            sdst_base = arith.addi(b, p_off, lane_offset, index)
                            sdst = arith.cast(b, sdst_base, int32)
                            lane_offset = arith.muli(b, lane, K // SG, index)
                            ssrc = arith.addi(b, sa64, arith.cast(b, lane_offset, int64), int64)
                            sdst_ptr = b.cluster_ptr(sdst)
                            ssrc_ptr = b.global_ptr(ssrc)
                            p_bar = bar(p["sfa_full"])
                            p_ptr = b.shared_index(p_bar)
                            nvvm.cp_async_bulk_shared_cluster_global(b, sdst_ptr, ssrc_ptr, p_ptr, b.i32(K // SG + 15 & ~15))

                        b.if_(arith.cmpi(b, ICmp.ULT, lane, M, index), copy)

                    b.if_(first, activation_scales)

                def activations():
                    for sub in range(PHASE_BLOCKS if not quant_in else 0):
                        lane_offset = arith.muli(b, lane, sb, index)
                        phase_blocks_pbx = pbx(PHASE_BLOCKS, sub)
                        blk = arith.addi(b, lane_offset, phase_blocks_pbx, index)
                        expect(bar(p["a_full"], blk), b.i32(ATOM))
                        blk_offset = arith.muli(b, blk, ATOM, index)
                        dst_base = arith.addi(b, sm, blk_offset, index)
                        dst = arith.cast(b, dst_base, int32)
                        blk_offset = arith.muli(b, blk, KG, index)
                        coords = [arith.cast(b, blk_offset, int32), b.i32(0)]
                        p_bar = bar(p["a_full"], blk)
                        p_ptr = b.shared_index(p_bar)
                        b.tma_load(dst, tmap[0], p_ptr, coords)

                b.if_(AND(first, feeds), activations)
                return ()

            phases(phase)

        tiles(tile)

    b.if_(arith.cmpi(b, ICmp.EQ, warp, WN * WK, index), producer)
    if quant_in:
        emit_quant()

    # ---------------------------------------------------------------- consumer warps 0 .. 15
    zero_f = b.f32("0.0")

    def lds(addr):
        addr_ptr = b.shared_index(addr)
        return b.ld(addr_ptr, int32, pointer_type=SHARED_PTR)

    def scale_of(word, g):          # byte g of a packed UE8M0 word as 2^(e - 127) (HALOps decode_packed_ue8m0_word)
        word_high = arith.shrui(b, word, 8 * g, int32)
        e = arith.andi(b, word_high, 255, int32)
        e_shifted = arith.shli(b, e, 23, int32)
        return arith.bitcast(b, e_shifted, int32, float32)

    def consumer():
        warp_n = arith.remui(b, warp, WN, index)
        warp_k = arith.divui(b, warp, WN, index)
        pair_rank = arith.andi(b, warp_n, c1, index)                       # which sub-block of a phase this warp takes
        pair_n = arith.subi(b, warp_n, pair_rank, index)                    # first warp_n of its pair (rows pair_n * 8 .. + 16 of the tile)
        row = arith.shrui(b, lane, 2, index)
        col = arith.andi(b, lane, 3, index)
        row_offset = arith.muli(b, row, 128, index)
        col_offset = arith.muli(b, col, 4, index)
        frag_off = arith.addi(b, row_offset, col_offset, index)      # row * 128 + col * 4 inside a swizzled atom

        def tile(it):
            first = arith.cmpi(b, ICmp.EQ, it, c0, index)
            si = arith.remui(b, it, SFB_STAGES, index)
            sr = arith.divui(b, it, SFB_STAGES, index)
            p_bar = bar(p["sfb_full"], si)
            sr_par = par(sr)
            wait(p_bar, sr_par)
            p_off = off(p['sfb_off'])
            si_offset = arith.muli(b, si, b.index(4 * p["slot_ints"]), index)
            sfb_slot = arith.addi(b, p_off, si_offset, index)

            def phase(pb, pbx, *out):
                out = list(out)
                it_offset = arith.muli(b, it, nph, index)
                g_pbx = pbx(1, 0)
                g = arith.addi(b, it_offset, g_pbx, index)
                idx = arith.remui(b, g, STAGES, index)
                rnd = arith.divui(b, g, STAGES, index)
                warp_k_offset = arith.muli(b, warp_k, STAGES, index)
                ring = arith.addi(b, warp_k_offset, idx, index)               # b_full slot / ring stage of this K split

                def activations_landed():
                    for sub in range(0 if quant_in else PHASE_BLOCKS):
                        warp_k_offset = arith.muli(b, warp_k, sb, index)
                        phase_blocks_pbx = pbx(PHASE_BLOCKS, sub)
                        warp_k_index = arith.addi(b, warp_k_offset, phase_blocks_pbx, index)
                        p_bar = bar(p["a_full"], warp_k_index)
                        wait(p_bar, b.i32(0))

                b.if_(first, activations_landed)
                p_bar = bar(p["b_full"], ring)
                rnd_par = par(rnd)
                wait(p_bar, rnd_par)
                nvvm.bar_warp_sync(b, b.i32(-1))
                warp_k_offset = arith.muli(b, warp_k, sb, index)
                phase_blocks_pbx = pbx(PHASE_BLOCKS, 0)
                blk_base = arith.addi(b, pair_rank, phase_blocks_pbx, index)
                blk = arith.addi(b, warp_k_offset, blk_base, index)     # this warp's k-block of the phase
                p_off = off(p['b_off'])
                ring_offset = arith.muli(b, ring, b.index(p["stage_bytes"]), index)
                w_atom_base = arith.addi(b, p_off, ring_offset, index)
                pair_rank_offset = arith.muli(b, pair_rank, WN * ATOM, index)
                pair_n_offset = arith.muli(b, pair_n, ATOM, index)
                w_atom_base_2 = arith.addi(b, pair_rank_offset, pair_n_offset, index)
                w_atom = arith.addi(b, w_atom_base, w_atom_base_2, index)
                blk_offset = arith.muli(b, blk, ATOM, index)
                a_atom = arith.addi(b, sm, blk_offset, index)
                acc = []
                for g4 in range(SG // 8):              # 4 k-groups of 32
                    def frag(atom, g4=g4):
                        row_xor = arith.xori(b, 2 * g4, row, index)
                        lo = arith.andi(b, row_xor, 7, index)
                        row_xor = arith.xori(b, 2 * g4 + 1, row, index)
                        hi = arith.andi(b, row_xor, 7, index)
                        base = arith.addi(b, atom, frag_off, index)
                        lo_offset = arith.muli(b, lo, 16, index)
                        base_index = arith.addi(b, base, lo_offset, index)
                        base_index_value = lds(base_index)
                        hi_offset = arith.muli(b, hi, 16, index)
                        base_index_2 = arith.addi(b, base, hi_offset, index)
                        return (base_index_value, lds(base_index_2))
                    top = frag(w_atom)
                    bot = frag(arith.addi(b, w_atom, ATOM, index))
                    act = frag(a_atom)
                    r = nvvm.mma_sync(b, [top[0], bot[0], top[1], bot[1]], act, [zero_f] * 4, int32, int32, float32, F32X4_STRUCT,
                                      (16, 8, 32), nvvm.MMALayout.ROW, nvvm.MMALayout.COL, a_ptx_type=nvvm.MMATypes.E4M3, b_ptx_type=nvvm.MMATypes.E4M3)
                    acc.append([llvm.extractvalue(b, r, [j], F32X4_STRUCT) for j in range(4)])
                if (rolled or pb == 0) and not quant_in:

                    def emit_wait():
                        p_bar = bar(p["sfa_full"])
                        return wait(p_bar, b.i32(0))

                    initial = AND(first, arith.cmpi(b, ICmp.EQ, pb, c0, index)) if rolled else first
                    b.if_(initial, emit_wait)
                p_off = off(p['sfa_off'])
                blk_offset = arith.muli(b, blk, 4, index)
                sfa_row = arith.addi(b, p_off, blk_offset, index)
                blk_offset = arith.muli(b, blk, 4, index)
                sfb_row = arith.addi(b, sfb_slot, blk_offset, index)
                pair_n_offset = arith.muli(b, pair_n, 8, index)
                wrow = arith.addi(b, pair_n_offset, row, index)       # weight row of the tile that this lane holds
                wrow_offset = arith.muli(b, wrow, 4 * pitch, index)
                rs_top_base = arith.addi(b, sfb_row, wrow_offset, index)
                rs_top = lds(rs_top_base)
                wrow_plus_8 = arith.addi(b, wrow, 8, index)
                wrow_offset = arith.muli(b, wrow_plus_8, 4 * pitch, index)
                rs_bot_base = arith.addi(b, sfb_row, wrow_offset, index)
                rs_bot = lds(rs_bot_base)
                col_offset = arith.muli(b, col, 2, index)
                col_offset_2 = arith.muli(b, col_offset, 4 * pitch, index)
                cw0_base = arith.addi(b, sfa_row, col_offset_2, index)
                cw0 = lds(cw0_base)
                col_offset = arith.muli(b, col, 2, index)
                cw1_base = arith.addi(b, col_offset, c1, index)
                col_offset_2 = arith.muli(b, cw1_base, 4 * pitch, index)
                cw1_base_2 = arith.addi(b, sfa_row, col_offset_2, index)
                cw1 = lds(cw1_base_2)
                for g4 in range(SG // 8):
                    c_s0 = scale_of(cw0, g4)
                    c_s1 = scale_of(cw1, g4)
                    r_t = scale_of(rs_top, g4)
                    r_b = scale_of(rs_bot, g4)
                    # MMA fragment order is top-left, top-right, bottom-left, bottom-right.
                    for j, (row_scale, col_scale) in enumerate(((r_t, c_s0), (r_t, c_s1),
                                                          (r_b, c_s0), (r_b, c_s1))):
                        factor = arith.mulf(b, row_scale, col_scale, float32)
                        out[j] = nvvm.fma(b, acc[g4][j], factor, out[j], nvvm.FPRoundingMode.RN, float32)
                nvvm.bar_warp_sync(b, b.i32(-1))

                def emit_arrive():
                    p_bar = bar(p["b_empty"], idx)
                    arrive(p_bar)

                on_lane0(emit_arrive)
                return out

            out = phases(phase, [zero_f] * 4, loop=rolled)
            nvvm.bar_warp_sync(b, b.i32(-1))

            def emit_arrive():
                p_bar = bar(p["sfb_empty"], si)
                arrive(p_bar)

            on_lane0(emit_arrive)
            ai = arith.remui(b, it, ACC_STAGES, index)
            ar = arith.divui(b, it, ACC_STAGES, index)
            warp_k_offset = arith.muli(b, warp_k, 2, index)
            split = arith.addi(b, warp_k_offset, pair_rank, index)
            for half in range(2):
                ai_offset = arith.muli(b, ai, WN, index)
                acc_col_base = arith.addi(b, ai_offset, pair_n, index)
                acc_col = arith.addi(b, acc_col_base, half, index)
                p_bar = bar(p["acc_empty"], acc_col)
                wait(p_bar, par_inv(ar))
                p_off = off(p['acc_off'])
                acc_col_offset = arith.muli(b, acc_col, b.index(p["acc_slot"]), index)
                slot = arith.addi(b, p_off, acc_col_offset, index)
                for t in range(2):
                    split_offset = arith.muli(b, split, 64, index)
                    col_offset = arith.muli(b, col, 2, index)
                    e_base = arith.addi(b, col_offset, t, index)
                    col_offset_2 = arith.muli(b, e_base, 8, index)
                    e_base_2 = arith.addi(b, col_offset_2, row, index)
                    e = arith.addi(b, split_offset, e_base_2, index)
                    e_offset = arith.muli(b, e, 4, index)
                    slot_index = arith.addi(b, slot, e_offset, index)
                    slot_ptr = b.shared_index(slot_index)
                    b.st(out[2 * half + t], slot_ptr, float32, pointer_type=SHARED_PTR)
                nvvm.bar_warp_sync(b, b.i32(-1))

                def emit_arrive(acc_col=acc_col):
                    p_bar = bar(p["acc_full"], acc_col)
                    arrive(p_bar)

                on_lane0(emit_arrive)

        tiles(tile)

    b.if_(arith.cmpi(b, ICmp.ULT, warp, WN * WK, index), consumer)

    # ---------------------------------------------------------------- epilogue warps 17, 18: warp_n = warp - 17
    def epilogue():
        e_n = arith.subi(b, warp, WN * WK + 1, index)
        e_row = arith.shrui(b, lane, 2, index)
        e_col = arith.andi(b, lane, 3, index)

        def sum_col(acc_col):
            """sum of the 2 * WK K-split partial sums of this lane's two outputs of an accumulator column, in split order (HALOps ll_epilogue_warp)"""
            p_off = off(p['acc_off'])
            acc_col_offset = arith.muli(b, acc_col, b.index(p["acc_slot"]), index)
            slot_base = arith.addi(b, p_off, acc_col_offset, index)
            lane_offset = arith.muli(b, lane, 8, index)
            slot = arith.addi(b, slot_base, lane_offset, index)
            tot = [zero_f, zero_f]
            for split in range(2 * WK):
                slot_index = arith.addi(b, slot, split * 256, index)
                slot_ptr = b.shared_index(slot_index)
                r2 = b.ld(slot_ptr, float32x2, alignment=8, pointer_type=SHARED_PTR)
                for i in range(2):
                    r2_element = llvm.extractelement(b, r2, b.i32(i), float32x2)
                    tot[i] = arith.addf(b, tot[i], r2_element, float32)
            return tot


        def tile(it):
            ai = arith.remui(b, it, ACC_STAGES, index)
            ar = arith.divui(b, it, ACC_STAGES, index)
            it_offset = arith.muli(b, it, grid, index)
            tile_n = arith.addi(b, block_x, it_offset, index)
            ai_offset = arith.muli(b, ai, WN, index)
            cols = (arith.addi(b, ai_offset, e_n, index),)
            p_bar = bar(p["acc_full"], cols[0])
            ar_par = par(ar)
            wait(p_bar, ar_par)
            tot = sum_col(cols[0])
            tile_n_offset = arith.muli(b, tile_n, BN, index)
            e_n_offset = arith.muli(b, e_n, 8, index)
            ocol_base = arith.addi(b, tile_n_offset, e_n_offset, index)
            if fused:
                reduce_down_row(b, plan.problem, lane, e_row, e_col, ocol_base, tot, d64, *comm)
                # One tile only. Every warp counts once after its final slot clear.
                nvvm.bar_warp_sync(b, b.i32(-1))
                on_lane0(lambda: increment_counter(b, comm[0]))
                return
            e_col_offset = arith.muli(b, e_col, 2, index)
            ocol = arith.addi(b, ocol_base, e_col_offset, index)
            row_stride = N
            def store():
                e_row_offset = arith.muli(b, e_row, row_stride, index)
                addr_base = arith.addi(b, e_row_offset, ocol, index)
                e_row_offset_2 = arith.muli(b, addr_base, 2, index)
                addr = arith.addi(b, d64, arith.cast(b, e_row_offset_2, int64), int64)
                values = tot
                if isinstance(plan.problem, GateProjection):
                    values = [sigmoid_rn(b, round_bf16(b, v)) for v in tot]
                pk = bf16x2(b, values[1], values[0])
                addr_ptr = b.global_ptr(addr)
                b.st(pk, addr_ptr, int32)

            b.if_(arith.cmpi(b, ICmp.ULT, e_row, M, index), store)
            nvvm.bar_warp_sync(b, b.i32(-1))

            def release():
                for c_ in cols:
                    p_bar = bar(p["acc_empty"], c_)
                    arrive(p_bar)

            on_lane0(release)

        tiles(tile)

    b.if_(arith.cmpi(b, ICmp.UGE, warp, WN * WK + 1, index), epilogue)
    return name, b.func(name, max_threads=THREADS, cluster=(1, 1, 1)), (grid + (M if prep is not None else 0), 1, 1), (THREADS, 1, 1), p["total"]


def gated_pair(b, value, gate):
    activation = bf16_halves(b, value)
    factors = bf16_halves(b, gate)
    lo, hi = (nvvm.mulf(b, x, y, float32, rnd=nvvm.FPRoundingMode.RN, ftz=True)
              for x, y in zip(activation, factors))
    return bf16x2(b, hi, lo)
