"""Tensor-core (TF32 mma.sync m16n8k8) kernel for matmul-class contractions, built with the dialect builders.

Same pattern and legality check as the FP32 matmul generator, but the per-thread FMA tile is
replaced by warp-level mma.sync. Inputs are rounded to TF32 (cvt.rna) when
they are written to shared memory, so fragments are read back already
rounded. This changes numerics (10-bit mantissa products, fp32 accumulate),
so it is opt-in through AIC_TF32=1.

Fragment layouts for mma.m16n8k8.row.col tf32 (g = lane / 4, t = lane % 4):
  A: a0=A[g][t]  a1=A[g+8][t]  a2=A[g][t+4]  a3=A[g+8][t+4]
  B: b0=B[t][g]  b1=B[t+4][g]
  C: c0=C[g][2t] c1=C[g][2t+1] c2=C[g+8][2t] c3=C[g+8][2t+1]

Main loops (one per pipeline): mbarrier multistage (mbar), CUTLASS-style multistage (ms), cp.async ring of `stages` tiles
(staged) and the synchronous register-staged loop.
"""

from aic.core.codegen.dtypes import (
    GENERIC_PTR,
    GLOBAL_PTR,
    PRIVATE,
    SHARED_PTR,
    WORKGROUP,
    float32,
    float32x2,
    index,
    int1,
    int32,
    int64,
    llvm_struct,
    memref_type,
    smem_type,
)
from aic.core.codegen.dtypes import vector as vector_type
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.nvgpu.generic.broadcast import max_contiguous_width
from aic.core.codegen.nvgpu.matmul.common.access import guarded_load, guarded_store
from aic.core.codegen.nvgpu.matmul.common.sliced_k import reduce_slices, scratch_type
from aic.core.codegen.nvgpu.matmul.common.split_k import partition_views, validate_partition_binding
from aic.core.codegen.nvgpu.matmul.kernel import MatmulKernel
from aic.core.dialects import arith, gpu, llvm, memref, nvgpu, nvvm, vector
from aic.core.dialects import math as fmath
from aic.core.dialects.arith import FCmp, ICmp
from aic.core.errors import PolyUnsupported

from .plan import MmaSyncPlan


def emit(plan, name, *, accumulate=False, epilogue=None, arrays=(), batch=None, partial_count=1):
    if not isinstance(plan, MmaSyncPlan) or plan.smem_layout is None or plan.options is None:
        raise PolyUnsupported("mma.sync requires a lowered MMA plan")

    if batch != plan.batch or type(batch) is not type(plan.batch):
        raise PolyUnsupported("batch must match the lowered MMA plan")
    geometry = plan.geometry
    M, N, K = geometry.compute_shape
    BM, BN, BK = geometry.tiling.block
    TM, TN = geometry.tiling.warp
    WM, WN = geometry.tiling.partitions(geometry.tiling.warp)
    slices = geometry.tiling.k_slices
    if slices > 1 and (accumulate or batch is not None):
        raise PolyUnsupported("sliced K requires a zero-initialized single GEMM")
    threads = 32 * WM * WN
    NT = threads * slices
    IM, IN, IK = geometry.mma.shape
    MT, NTL, KS = TM // IM, TN // IN, BK // IK // slices
    acc_ty = plan.problem.dtype_acc
    acc_count = plan.accumulators_per_lane
    result_ty = llvm_struct(acc_ty, count=acc_count)
    registers = MT * NTL * acc_count
    validate_partition_binding(plan, partial_count, arrays, accumulate, batch, epilogue,
                               dense=batch is not None or plan.options.runtime_strides or plan.options.uniform_offsets,
                               vector_inputs=plan.options.staged)
    if not arrays:
        raise PolyUnsupported("mma.sync requires explicit operands")
    C = arrays[2]
    if plan.options.distributed_store and (epilogue is not None or max_contiguous_width([(C, 0)], N, contiguous=2) != 2):
        raise PolyUnsupported("distributed MMA stores require aligned contiguous output without an epilogue")
    epi = epilogue
    nb = batch
    SK = geometry.distribution.split_k
    Ktot = K
    if SK > 1:
        if nb is None:
            raise PolyUnsupported("split-K requires a batched contraction")
        if epi is not None:
            raise PolyUnsupported("split-K requires postprocessing after the final reduction")
        if K % SK or (K // SK) % BK:
            raise PolyUnsupported("split-K must divide K into whole BK tiles")
        K = K // SK
    zero_acc = not accumulate or SK > 1                              # accumulators start at zero (split-K: C was zeroed by a fill kernel)
    stages = geometry.pipeline.stages
    # cp.async needs 16-byte aligned rows (K % 4 == 0 for A, N % 4 == 0 for B); ragged M, N, K edges are zero-filled
    options = plan.options
    staged, ragged = options.staged, options.ragged
    smem = plan.smem_layout
    SA, SB = smem.stride_a, smem.stride_b
    swz, ldm = smem.swizzle, smem.ldmatrix
    ms = staged and stages >= 3 and geometry.pipeline.multistage
    mbar = ms and geometry.pipeline.mbarrier
    dbg_clock = options.debug_clock
    round_at = options.round_at
    if staged:   # cp.async multistage pipeline: shared tiles carry a leading stage dimension
        tas = memref_type((stages, BM, SA), float32, WORKGROUP)
        tbs = memref_type((stages, BK, SB), float32, WORKGROUP)
    else:
        tas = memref_type((BM, SA), float32, WORKGROUP)
        tbs = memref_type((BK, SB), float32, WORKGROUP)
    tacc = memref_type(registers, acc_ty, PRIVATE)
    tdbg = memref_type(4, int64, PRIVATE)
    tring = memref_type(stages, int64, PRIVATE) if dbg_clock and mbar else None
    # uniform-offset addressing for the global side of cp.async (CUTLASS' [R.64 + UR] form): the source of chunk `it` is
    # one per-iteration base plus a loop-invariant offset that ptxas cannot fold into an immediate because it is
    # multiplied by a runtime 1 (nctaid.z, warp uniform). Without it each chunk gets its own 64-bit pointer add.
    # runtime row strides as kernel arguments (what CUTLASS does with lda/ldb): the per-chunk row offsets are then
    # uniform values loaded from the parameter bank instead of compile-time constants
    # cp.async from one loop-carried global pointer per operand plus runtime-stride offsets, the way CUTLASS does it;
    # keeps LLVM's loop strength reduction from turning every chunk into its own induction pointer
    asmcp = options.asmcp
    rtstride = options.runtime_strides
    uroff = options.uniform_offsets
    pipe = geometry.pipeline.fragment_prefetch
    rna_mode = options.rna_mode
    rna = options.rna
    nozfill = options.debug_no_zfill

    args = [a.mr() for a in arrays] + ([int64, int64] if rtstride else [])
    private = [tacc] + ([tdbg] + ([tring] if mbar else []) if dbg_clock and ms else [])
    b = KernelBuilder(args, workgroup=[] if staged else [tas, tbs], private=private)
    c = b.index
    zero = b.f32(0.0)
    writer = epi.bind(b, b.bind_arrays(arrays), contiguous=2) if epi else None
    one = nvvm.read_ptx_sreg_nctaid_z(b.constants) if rna_mode in ("imad", "mix") else None   # a runtime 1
    acc = (b.private[0], tacc)
    dbg = (b.private[1], tdbg) if dbg_clock and ms else None
    ring = (b.private[2], tring) if dbg_clock and mbar else None
    mA, mB, mC = zip(b.args[:3], b.arg_types[:3])
    if partial_count > 1:
        mA, mB, mC = partition_views(b, (mA, mB, mC), M, N, K, partial_count)
    lt = lambda u, v: arith.cmpi(b, ICmp.SLT, u, v, index)

    dyn_bytes = 0
    if staged:   # > 48 KB of shared memory has to be dynamic
        a_bytes = stages * BM * SA * 4
        dyn_bytes = a_bytes + stages * BK * SB * 4
        dyn_ty = smem_type("?")
        dyn = (gpu.dynamic_shared_memory(b, dyn_ty), dyn_ty)
        As = (memref.view(b, dyn, c(0), [], tas), tas)
        Bs = (memref.view(b, dyn, c(a_bytes), [], tbs), tbs)
        if mbar:    # 2 * stages 8-byte mbarriers behind the tiles
            tmb = memref_type(2 * stages, int64, WORKGROUP)
            mbars = (memref.view(b, dyn, c(dyn_bytes), [], tmb), tmb)
            dyn_bytes += 16 * stages
    else:
        As, Bs = zip(b.workgroup, b.workgroup_types)

    if nb is not None:
        block_z = b.block_z_index()
        if SK == 1:
            bb = block_z
            ks = None
        else:
            bb = arith.divui(b, block_z, SK, index)
            ks = arith.remui(b, block_z, SK, index)
        a_offset = arith.muli(b, bb, M * Ktot, index)
        b_offset = arith.muli(b, bb, Ktot * N, index)
        c_offset = arith.muli(b, bb, M * N, index)
        if SK > 1:
            ks_offset = arith.muli(b, ks, K, index)
            a_offset = arith.addi(b, a_offset, ks_offset, index)
            ks_offset = arith.muli(b, ks, K * N, index)
            b_offset = arith.addi(b, b_offset, ks_offset, index)
        ta = memref_type((M, K), float32, strides=(Ktot, 1), offset="?")
        tb = memref_type((K, N), float32, strides=(N, 1), offset="?")
        tc = memref_type((M, N), float32, strides=(N, 1), offset="?")
        mA = (memref.reinterpret_cast(b, mA, a_offset, [M, K], [Ktot, 1], ta), ta)
        mB = (memref.reinterpret_cast(b, mB, b_offset, [K, N], [N, 1], tb), tb)
        mCb = (memref.reinterpret_cast(b, mC, c_offset, [M, N], [N, 1], tc), tc)
        if SK > 1:
            Cp = memref.extract_aligned_pointer_as_index(b, mC)
        mC = mCb
    block_x = b.block_x_index()
    block_y = b.block_y_index()
    thread_x = b.thread_x_index()
    flat = lambda mem, n: (memref.reinterpret_cast(b, mem, 0, [n], [1], memref_type(n, float32)), memref_type(n, float32))
    if rtstride:
        lda_idx = arith.cast(b, b.args[-2], index)
        ldb_idx = arith.cast(b, b.args[-1], index)
        Af = flat(mA, M * K)
        Bf = flat(mB, K * N)
    if uroff:
        grid_size_z = b.read_grid_size_z()
        one_idx = arith.index_castui(b, grid_size_z, int32, index)
        Af = flat(mA, M * K)
        Bf = flat(mB, K * N)
    GX, GMT, partitions = geometry.grid
    group = min(geometry.distribution.group_m, GMT)
    if group > 1:
        # grouped rasterization: consecutive blocks (dispatch order is bx fastest, then by) cover `group` rows of
        # tiles, so one wave of resident blocks touches about (group*BM + wave/group*BN) * K elements instead of
        # all of B (or A), which is what keeps the working set inside L2
        block_y_offset = arith.muli(b, block_y, GX, index)
        pid = arith.addi(b, block_y_offset, block_x, index)
        per = group * GX
        pid_div_per = arith.divui(b, pid, per, index)
        first = arith.muli(b, pid_div_per, group, index)
        if GMT % group == 0:
            gsz = c(group)
        else:
            gmt_minus_first = arith.subi(b, GMT, first, index)
            gsz = arith.minui(b, gmt_minus_first, group, index)
        local = arith.remui(b, pid, per, index)
        local_mod_gsz = arith.remui(b, local, gsz, index)
        mt = arith.addi(b, first, local_mod_gsz, index)
        nt = arith.divui(b, local, gsz, index)
    else:
        mt = block_y
        nt = block_x
    row0 = arith.muli(b, mt, BM, index)
    col0 = arith.muli(b, nt, BN, index)
    warp = arith.divui(b, thread_x, 32, index)
    if slices > 1:
        slice_id = arith.divui(b, thread_x, threads, index)
        tid = arith.remui(b, thread_x, threads, index)
        warp = arith.remui(b, warp, WM * WN, index)
    lane = arith.remui(b, thread_x, 32, index)
    gq = arith.divui(b, lane, 4, index)
    tq = arith.remui(b, lane, 4, index)
    wm = arith.divui(b, warp, WN, index)
    wn = arith.remui(b, warp, WN, index)
    wrow = arith.muli(b, wm, TM, index)     # warp origin inside the block tile
    wcol = arith.muli(b, wn, TN, index)
    if ldm:
        lane_mod_8 = arith.remui(b, lane, 8, index)
        lane_div_8 = arith.divui(b, lane, 8, index)
        lane_local = arith.remui(b, lane_div_8, 2, index)
        lane_offset = arith.muli(b, lane_local, 8, index)
        lrow_base = arith.addi(b, lane_mod_8, lane_offset, index)
        lrow = arith.addi(b, wrow, lrow_base, index)
        lane_div_16 = arith.divui(b, lane, 16, index)
        lcol = arith.muli(b, lane_div_16, 4, index)
    CA = BK // 4        # 16-byte chunks per A row

    def a_swizzle_mask(row):
        """XOR key for an A row: eight consecutive rows must land on eight different 16-byte slots of a 128-byte bank line"""
        if CA >= 8:
            return arith.remui(b, row, 8, index)
        else:
            row_group = arith.divui(b, row, 8 // CA, index)
            return arith.remui(b, row_group, CA, index)

    if swz:
        lsw = a_swizzle_mask(arith.remui(b, lane, 8, index))          # row % 8 == lane % 8 for every ldmatrix row
        lq = arith.divui(b, lane, 16, index)
        fx = arith.muli(b, tq, 2, index)                      # B key: k % 4 == t, chunk pairs of 4 k rows disjoint
        wc4 = arith.divui(b, wcol, 4, index)
        gq4 = arith.divui(b, gq, 4, index)
        gqm = arith.remui(b, gq, 4, index)

    def atomic_add_partial_sum(val, r, col, conds):
        """split-K partial sum into C: one relaxed gpu-scope atomic add (red.add.f32) on the unsplit output"""
        def add():
            bb_offset = arith.muli(b, bb, M, index)
            flat_base = arith.addi(b, bb_offset, r, index)
            n_offset = arith.muli(b, flat_base, N, index)
            flat_ = arith.addi(b, n_offset, col, index)
            flat_offset = arith.muli(b, flat_, 4, index)
            pa = arith.addi(b, Cp, flat_offset, index)
            pa_i64 = arith.cast(b, pa, int64)
            ptr = llvm.inttoptr(b, pa_i64, int64, GENERIC_PTR)
            llvm.atomicrmw(b, llvm.AtomicBinOp.FADD, ptr, val, llvm.AtomicOrdering.MONOTONIC, float32,
                           syncscope=llvm.SyncScope.DEVICE, ignore_denormal_mode=True)
        cond = arith.all_of(b, conds)
        if cond is None:
            add()
        else:
            b.if_(cond, add)

    def to_tf32(v):
        v_convert_float_to_tf32 = nvvm.convert_float_to_tf32(b, v, rnd=nvvm.FPRoundingMode.RNA)
        return arith.bitcast(b, v_convert_float_to_tf32, int32, float32)

    def encode_fragment_register(v):
        """fragment register for a value read from shared memory (see `rna` above)"""
        if not (staged and rna) or (ms and round_at != "load"):
            return arith.bitcast(b, v, float32, int32)
        if rna_mode in ("int", "cutlass", "imad", "mix"):
            return round_tf32_register(arith.bitcast(b, v, float32, int32))
        v_to_tf32 = to_tf32(v)
        return arith.bitcast(b, v_to_tf32, float32, int32)

    rnd_idx = [0]
    half_ulp = b.i32(4096)
    keep = b.i32(-8192)     # TF32 rounding of the raw bits: add half an ulp, drop the low 13 bits

    def round_tf32_register(u):
        if not (staged and rna):
            return u
        if rna_mode == "int":
            u_index = arith.addi(b, u, half_ulp, int32)
            return arith.andi(b, u_index, keep, int32)
        if rna_mode in ("imad", "mix"):
            # x * one + 0x1000 with `one` a runtime 1 (nctaid.z): ptxas cannot fold it to IADD3, so the add runs as IMAD on
            # the FMA pipe instead of the ALU pipe; "mix" sends every other register through a plain add (ALU pipe)
            rnd_idx[0] += 1
            if rna_mode == "mix" and rnd_idx[0] % 2:
                return arith.addi(b, u, half_ulp, int32)
            u_offset = arith.muli(b, u, one, int32)
            return arith.addi(b, u_offset, half_ulp, int32)
        if rna_mode == "cutlass":   # CUTLASS' sequence: add 0x1000 unless the value is inf/nan; the mma ignores the low 13 bits
            u_f32 = arith.bitcast(b, u, int32, float32)
            inf = arith.cmpf(b, FCmp.UGE, fmath.absf(b, u_f32, float32), b.f32("0x7F800000"), float32)
            u_index = arith.addi(b, u, half_ulp, int32)
            return arith.select(b, inf, u, u_index, int32)
        u_f32 = arith.bitcast(b, u, int32, float32)
        u_to_tf32 = to_tf32(u_f32)
        return arith.bitcast(b, u_to_tf32, float32, int32)

    def round_tf32_fragments(fr):
        return [[round_tf32_register(x) for x in r] for r in fr[0]], [[round_tf32_register(x) for x in r] for r in fr[1]]

    def output_bounds(r, col):
        return (lt(r, c(M)) if M % BM else None, lt(col, c(N)) if N % BN else None)

    # output coordinate of accumulator element (i, j, e): see layout above
    def output_coords(i, j, e):
        r_base = arith.addi(b, row0, wrow, index)
        r = arith.addi(b, r_base, c(i * 16 + (8 if e >= 2 else 0)), index)
        r = arith.addi(b, r, gq, index)
        col_base = arith.addi(b, col0, wcol, index)
        col = arith.addi(b, col_base, j * 8 + e % 2, index)
        tq_offset = arith.muli(b, tq, 2, index)
        col = arith.addi(b, col, tq_offset, index)
        return r, col

    for i in range(MT):
        for j in range(NTL):
            for e in range(acc_count):
                if not zero_acc:
                    r, col = output_coords(i, j, e)
                else:
                    r = None
                    col = None
                v = zero if zero_acc else guarded_load(b, mC, [r, col], output_bounds(r, col), zero)
                memref.store(b, v, acc, [c((i * NTL + j) * acc_count + e)])

    # The swizzle keys repeat every eight K elements. Offset only the
    # A chunk number and B row, leaving the output coordinates unchanged.
    b_row = tq
    if slices > 1:
        lq = arith.addi(b, lq, arith.muli(b, slice_id, 2 * KS, index), index)
        b_row = arith.addi(b, tq, arith.muli(b, slice_id, IK * KS, index), index)

    def load_mma_fragments(sp, ks):
        """the A and B fragments of k-group `ks` (sp: [the stage index] of a staged tile, else [])"""
        kcol = arith.addi(b, tq, ks * 8, index)
        kcol4 = arith.addi(b, kcol, 4, index)
        afr = []
        for i in range(MT):
            if ldm:   # one ldmatrix.x4 = a0..a3: matrices (rows 0-7|8-15) x (k 0-3|4-7), 16 B per row
                rr = arith.addi(b, lrow, i * 16, index)
                if swz:
                    lq_index = arith.addi(b, lq, 2 * ks, index)
                    lsw_xor = arith.xori(b, lq_index, lsw, index)
                    cc = arith.muli(b, lsw_xor, 4, index)
                else:
                    cc = arith.addi(b, lcol, ks * 8, index)
                v = nvgpu.ldmatrix(b, As[0], sp + [rr, cc], tas, vector_type((4, 1), float32), 4)
                afr.append([encode_fragment_register(vector.extract(b, v, [e, 0], vector_type((4, 1), float32), float32)) for e in range(4)])
                continue
            wrow_index = arith.addi(b, wrow, i * 16, index)
            rb = arith.addi(b, wrow_index, gq, index)
            rb8 = arith.addi(b, rb, 8, index)
            afr.append([encode_fragment_register(memref.load(b, As, sp + [rr, cc])) for rr, cc in ((rb, kcol), (rb8, kcol), (rb, kcol4), (rb8, kcol4))])
        bfr = []
        cols = {}
        for j in range(NTL):
            if swz:   # column nb = wcol + 8j + g lives in chunk (wc4 + 2j + g/4) ^ (2t), word g%4
                # the xor only touches the low 3 chunk bits, so chunk(j + 4) = chunk(j) + 8: four columns, rest immediates
                if j >= 4:
                    col = arith.addi(b, cols[j % 4], (j // 4) * 32, index)
                else:
                    gq4_index = arith.addi(b, gq4, 2 * j, index)
                    col_base = arith.addi(b, wc4, gq4_index, index)
                    fx_xor = arith.xori(b, col_base, fx, index)
                    wc4_offset = arith.muli(b, fx_xor, 4, index)
                    col = arith.addi(b, wc4_offset, gqm, index)
                    cols[j] = col
            else:
                wcol_index = arith.addi(b, wcol, j * 8, index)
                col = arith.addi(b, wcol_index, gq, index)
            krow = arith.addi(b, b_row, ks * 8, index)
            krow4 = arith.addi(b, krow, 4, index)
            bfr.append([encode_fragment_register(memref.load(b, Bs, sp + [rr, col])) for rr in (krow, krow4)])
        return afr, bfr

    def emit_mma_step(afr, bfr, mid=None):
        """acc += A B for one k-group; mid() runs halfway through the mma sequence (its result is returned)"""
        out = None
        count = 0
        for i in range(MT):
            for j in range(NTL):
                if mid is not None and count == MT * NTL // 2:
                    out = mid()
                count += 1
                base = (i * NTL + j) * acc_count
                cin = [memref.load(b, acc, [c(base + e)]) for e in range(acc_count)]
                d = nvvm.mma_sync(b, afr[i], bfr[j], cin, int32, int32, acc_ty, result_ty, geometry.mma.shape, nvvm.MMALayout.ROW,
                                  nvvm.MMALayout.COL,
                                  a_ptx_type=nvvm.MMATypes.TF32, b_ptx_type=nvvm.MMATypes.TF32)
                for e in range(acc_count):
                    d_element = llvm.extractvalue(b, d, [e], result_ty)
                    memref.store(b, d_element, acc, [c(base + e)])
        return out

    def compute_stage(sp):
        if pipe:   # software pipeline: fragments of step ks+1 are requested before the mma of step ks
            cur = load_mma_fragments(sp, 0)
            for ks in range(KS):
                nxt = load_mma_fragments(sp, ks + 1) if ks + 1 < KS else None
                emit_mma_step(*cur)
                cur = nxt
        else:
            for ks in range(KS):
                emit_mma_step(*load_mma_fragments(sp, ks))

    def copy_async_16b(src, src_idx, dst, dst_idx, n):
        """one 16-byte cp.async (bypassing L1); n: the elements read (the rest are zero filled), None: all four"""
        return nvgpu.device_async_copy(b, src[0], src_idx, dst[0], dst_idx, 4, src[1], dst[1], src_elements=n, bypass_l1=True)

    def build_copy_ops(ktv, stage):
        """One closure per 16-byte cp.async of the tile at k = ktv into `stage`; a tile past K is zero-filled."""
        ktv_lt = lt(ktv, c(K))
        n = arith.select(b, ktv_lt, c(4), c(0), index)
        if nozfill:
            ktv = arith.minui(b, ktv, K - BK, index)

        def valid_copy_elements(conds):
            """source size in elements for one 16-byte chunk: 4 when every checked index is in range, else 0 (zero fill)"""
            ok = arith.all_of(b, [lt(i_, c(lim)) for i_, lim, rem in conds if rem])
            return n if ok is None else arith.select(b, ok, n, c(0), index)

        # chunk `it` of thread tx is element e = tx + it*NT. NT is a multiple of the chunks per row, so the row
        # only advances by a constant and the column part is the same for every chunk: one base pointer per
        # operand plus immediate offsets instead of a division, modulo and xor per chunk.
        shared = {}     # per-issue common sub-expressions (the per-iteration base index of A and B)
        rows_a = NT // CA
        rows_b = NT // (BN // 4)
        fast_a = NT % CA == 0
        fast_b = NT % (BN // 4) == 0
        row_a0 = arith.divui(b, thread_x, CA, index)
        col_a0 = arith.remui(b, thread_x, CA, index)
        kr_b0 = arith.divui(b, thread_x, BN // 4, index)
        col_b0 = arith.remui(b, thread_x, BN // 4, index)

        def linear_source_offset(key, base, ld, step, it):
            """the flat source index of chunk `it`: the per-issue base (made once by base()) plus `it` steps of `ld`"""
            if key not in shared:
                shared[key] = base()
            if it == 0:
                return shared[key]
            else:
                ld_offset = arith.muli(b, ld, it * step, index)
                return arith.addi(b, shared[key], ld_offset, index)

        def copy_a(it):
            if fast_a:
                row = arith.addi(b, row_a0, it * rows_a, index) if it else row_a0
                ch = col_a0
            else:
                e = arith.addi(b, thread_x, it * NT, index)
                row = arith.divui(b, e, CA, index)
                ch = arith.remui(b, e, CA, index)
            kc = arith.muli(b, ch, 4, index)
            if swz:
                ch_xor = arith.xori(b, ch, a_swizzle_mask(row), index)
                kcd = arith.muli(b, ch_xor, 4, index)
            else:
                kcd = kc
            gr = arith.addi(b, row0, row, index)
            gk = arith.addi(b, ktv, kc, index)
            nn = valid_copy_elements([(gr, M, M % BM), (gk, K, K % BK)]) if ragged else n
            if rtstride and fast_a:

                def a_source_base():
                    src_base = arith.addi(b, row0, row_a0, index)
                    lda_idx_offset = arith.muli(b, src_base, lda_idx, index)
                    src_base_2 = arith.addi(b, ktv, kc, index)
                    return arith.addi(b, lda_idx_offset, src_base_2, index)

                src = linear_source_offset("pa", a_source_base, lda_idx, rows_a, it)
                return copy_async_16b(Af, [src], As, [stage, row, kcd], nn)
            if uroff and fast_a:

                def a_source_base():
                    src_base = arith.addi(b, row0, row_a0, index)
                    k_offset = arith.muli(b, src_base, K, index)
                    src_base_2 = arith.addi(b, ktv, kc, index)
                    return arith.addi(b, k_offset, src_base_2, index)

                src = linear_source_offset("pa", a_source_base, one_idx, rows_a * K, it)
                return copy_async_16b(Af, [src], As, [stage, row, kcd], nn)
            return copy_async_16b(mA, [gr, gk], As, [stage, row, kcd], None if nozfill else nn)

        def copy_b(it):
            if fast_b:
                kr = arith.addi(b, kr_b0, it * rows_b, index) if it else kr_b0
                ch = col_b0
            else:
                e = arith.addi(b, thread_x, it * NT, index)
                kr = arith.divui(b, e, BN // 4, index)
                ch = arith.remui(b, e, BN // 4, index)
            nc = arith.muli(b, ch, 4, index)
            if swz:
                kr_mod_4 = arith.remui(b, kr, 4, index)
                kr_offset = arith.muli(b, kr_mod_4, 2, index)
                ch_xor = arith.xori(b, ch, kr_offset, index)
                ncd = arith.muli(b, ch_xor, 4, index)
            else:
                ncd = nc
            gk = arith.addi(b, ktv, kr, index)
            gc = arith.addi(b, col0, nc, index)
            nn = valid_copy_elements([(gk, K, K % BK), (gc, N, N % BN)]) if ragged else n
            if rtstride and fast_b:

                def b_source_base():
                    src_base = arith.addi(b, ktv, kr_b0, index)
                    ldb_idx_offset = arith.muli(b, src_base, ldb_idx, index)
                    src_base_2 = arith.addi(b, col0, nc, index)
                    return arith.addi(b, ldb_idx_offset, src_base_2, index)

                src = linear_source_offset("pb", b_source_base, ldb_idx, rows_b, it)
                return copy_async_16b(Bf, [src], Bs, [stage, kr, ncd], nn)
            if uroff and fast_b:

                def b_source_base():
                    src_base = arith.addi(b, ktv, kr_b0, index)
                    n_offset = arith.muli(b, src_base, N, index)
                    src_base_2 = arith.addi(b, col0, nc, index)
                    return arith.addi(b, n_offset, src_base_2, index)

                src = linear_source_offset("pb", b_source_base, one_idx, rows_b * N, it)
                return copy_async_16b(Bf, [src], Bs, [stage, kr, ncd], nn)
            return copy_async_16b(mB, [gk, gc], Bs, [stage, kr, ncd], None if nozfill else nn)

        # chunk -> thread mapping that keeps the chunks of one thread close in memory: a thread copies 2 consecutive
        # 16-byte chunks (one 32-byte sector) of an A row and, for B, chunks 128 bytes apart in the same row, so the
        # offsets between its chunks are small enough for the LDGSTS immediate and fewer 64-bit pointers are live
        LA = CA // 2
        WB = 8
        map2_mode = options.map2      # 0 | 1 (A and B) | b (B only)
        na = BM * BK // 4 // NT
        nbc = BK * BN // 4 // NT
        if map2_mode == "0":
            return [(lambda it=it: copy_a(it)) for it in range(na)] + [(lambda it=it: copy_b(it)) for it in range(nbc)]
        rpp_a = NT // LA
        rpp_b2 = NT // WB

        def copy_adjacent_a_chunks(p, j):
            if p:
                thread_x_div_la = arith.divui(b, thread_x, LA, index)
                row = arith.addi(b, thread_x_div_la, p * rpp_a, index)
            else:
                row = arith.divui(b, thread_x, LA, index)
            if j:
                thread_x_mod_la = arith.remui(b, thread_x, LA, index)
                thread_x_offset = arith.muli(b, thread_x_mod_la, 2, index)
                col = arith.addi(b, thread_x_offset, j, index)
            else:
                thread_x_mod_la_2 = arith.remui(b, thread_x, LA, index)
                col = arith.muli(b, thread_x_mod_la_2, 2, index)
            if swz:
                col_xor = arith.xori(b, col, a_swizzle_mask(row), index)
                kcd = arith.muli(b, col_xor, 4, index)
            else:
                kcd = arith.muli(b, col, 4, index)
            gr_base = arith.addi(b, row0, row, index)
            col_offset = arith.muli(b, col, 4, index)
            gr = gr_base
            gk = arith.addi(b, ktv, col_offset, index)
            return copy_async_16b(mA, [gr, gk], As, [stage, row, kcd], n)

        def copy_strided_b_chunks(p, j):
            if p:
                thread_x_div_wb = arith.divui(b, thread_x, WB, index)
                kr = arith.addi(b, thread_x_div_wb, p * rpp_b2, index)
            else:
                kr = arith.divui(b, thread_x, WB, index)
            if j:
                thread_x_mod_wb = arith.remui(b, thread_x, WB, index)
                col = arith.addi(b, thread_x_mod_wb, WB * j, index)
            else:
                col = arith.remui(b, thread_x, WB, index)
            if swz:
                kr_mod_4 = arith.remui(b, kr, 4, index)
                kr_offset = arith.muli(b, kr_mod_4, 2, index)
                col_xor = arith.xori(b, col, kr_offset, index)
                ncd = arith.muli(b, col_xor, 4, index)
            else:
                ncd = arith.muli(b, col, 4, index)
            gk_base = arith.addi(b, ktv, kr, index)
            col_offset = arith.muli(b, col, 4, index)
            gk = gk_base
            gc = arith.addi(b, col0, col_offset, index)
            return copy_async_16b(mB, [gk, gc], Bs, [stage, kr, ncd], n)

        cl = ([(lambda it=it: copy_a(it)) for it in range(na)] if map2_mode == "b"
              else [(lambda p=p, j=j: copy_adjacent_a_chunks(p, j)) for p in range(BM // rpp_a) for j in range(2)])
        cl += [(lambda p=p, j=j: copy_strided_b_chunks(p, j)) for p in range(BK // rpp_b2) for j in range((BN // 4) // WB)]
        assert len(cl) == na + nbc, "map2 chunk count"
        return cl

    def issue_stage_copies(ktv, stage):
        return nvgpu.device_async_create_group(b, [ch() for ch in build_copy_ops(ktv, stage)])

    def read_cycles():
        return b.read_clock64()

    def reset_cycle_counters():
        for slot in range(4):
            memref.store(b, b.i64(0), dbg, [c(slot)])

    def accumulate_cycles(slot, t0, t1):
        dbg_value = memref.load(b, dbg, [c(slot)])
        t1_minus_t0 = arith.subi(b, t1, t0, int64)
        dbg_index = arith.addi(b, dbg_value, t1_minus_t0, int64)
        memref.store(b, dbg_index, dbg, [c(slot)])

    def flatten_fragments(afr, bfr):
        return [v for r in afr for v in r] + [v for r in bfr for v in r]

    def unflatten_fragments(flat_):
        return [list(flat_[4 * i:4 * i + 4]) for i in range(MT)], [list(flat_[4 * MT + 2 * j:4 * MT + 2 * j + 2]) for j in range(NTL)]

    def load_initial_fragments():
        """the fragments of k-group 0 of stage 0, as the loop's first iter values"""
        fr = load_mma_fragments([c(0)], 0)
        return flatten_fragments(*(round_tf32_fragments(fr) if round_at != "load" else fr))

    def emit_mbarrier_pipeline():
        # Pipeline synchronisation with mbarriers instead of cp.async groups + bar.sync. Per stage s: full[s] completes
        # when every thread's cp.async for the tile has landed (cp.async.mbarrier.arrive.noinc), empty[s] completes when
        # every thread has finished reading the stage. A warp only waits for the data it is about to read and for the
        # stage it is about to overwrite, so warps can drift apart by up to a stage instead of meeting at a barrier.
        mbars_extract_aligned_pointer_as_index = memref.extract_aligned_pointer_as_index(b, mbars)
        mbars_i64 = arith.cast(b, mbars_extract_aligned_pointer_as_index, int64)
        mb0 = llvm.inttoptr(b, mbars_i64, int64, SHARED_PTR)

        def barrier_address(which, stage):          # which: 0 = full, 1 = empty; stage: index value
            stage_offset = arith.muli(b, stage, 8, index)
            off = arith.addi(b, stage_offset, which * stages * 8, index)
            off_i64 = arith.cast(b, off, int64)
            return b.gep(mb0, off_i64, pointer_type=SHARED_PTR)

        def wait_for_barrier(addr, parity):          # spin on mbarrier.test_wait.parity (try_wait needs sm_90)
            done = lambda: nvvm.mbarrier_test_wait(b, addr, parity, state_type=int32)
            b.while_(lambda: (arith.xori(b, done(), b.const(1, int1), int1),), lambda: ())

        def parity_of(idx_expr):            # (idx_expr) & 1 as i32
            idx_expr_i32 = arith.cast(b, idx_expr, int32)
            return arith.andi(b, idx_expr_i32, 1, int32)

        def init():
            for s in range(stages):
                for which in (0, 1):
                    nvvm.mbarrier_init(b, barrier_address(which, c(s)), b.i32(NT))

        b.if_(arith.cmpi(b, ICmp.EQ, thread_x, 0, index), init)       # thread 0 initialises all barriers, then one block barrier
        gpu.barrier(b)
        if dbg_clock:
            reset_cycle_counters()
        for s_i in range(stages - 1):               # prologue: tiles 0 .. S-2
            for ch in build_copy_ops(c(s_i * BK), c(s_i)):
                ch()
            nvvm.cp_async_mbarrier_arrive(b, barrier_address(0, c(s_i)), noinc=True)
            if dbg_clock:
                memref.store(b, read_cycles(), ring, [c(s_i)])
        wait_for_barrier(barrier_address(0, c(0)), b.i32(0))

        def body(kt, *carry):
            afr, bfr = unflatten_fragments(carry)
            it_idx = arith.divui(b, kt, BK, index)
            cur = arith.remui(b, it_idx, stages, index)
            it_idx_plus_1 = arith.addi(b, it_idx, 1, index)
            nxt = arith.remui(b, it_idx_plus_1, stages, index)
            it_idx_index = arith.addi(b, it_idx, stages - 1, index)
            wr = arith.remui(b, it_idx_index, stages, index)
            tile_w = arith.addi(b, it_idx, stages - 1, index)                 # tile issued in this iteration
            tm0 = read_cycles() if dbg_clock else None
            wr_mb_addr = barrier_address(1, wr)
            tile_w_div_stages = arith.divui(b, tile_w, stages, index)
            tile_w_index = arith.addi(b, tile_w_div_stages, 1, index)
            tile_w_parity_of = parity_of(tile_w_index)
            wait_for_barrier(wr_mb_addr, tile_w_parity_of)
            if dbg_clock:
                accumulate_cycles(0, tm0, read_cycles())             # waiting for the stage we want to overwrite (empty)
            chunks = build_copy_ops(arith.addi(b, kt, (stages - 1) * BK, index), wr)
            per = -(-len(chunks) // KS)
            for ks in range(KS):
                for ch in (chunks[ks * per:] if ks == KS - 1 else chunks[ks * per:(ks + 1) * per]):
                    ch()
                if ks == KS - 1:
                    nvvm.cp_async_mbarrier_arrive(b, barrier_address(0, wr), noinc=True)
                    if dbg_clock:
                        memref.store(b, read_cycles(), ring, [wr])
                if ks + 1 < KS:
                    nf = load_mma_fragments([cur], ks + 1)
                    if ks + 1 == KS - 1:        # last read of this stage: release it to the producers
                        nvvm.mbarrier_arrive(b, barrier_address(1, cur))
                else:
                    tm1 = read_cycles() if dbg_clock else None
                    nxt_mb_addr = barrier_address(0, nxt)
                    it_idx_plus_1 = arith.addi(b, it_idx, 1, index)
                    stages_group = arith.divui(b, it_idx_plus_1, stages, index)
                    it_idx_parity_of = parity_of(stages_group)
                    wait_for_barrier(nxt_mb_addr, it_idx_parity_of)
                    if dbg_clock:
                        te = read_cycles()
                        iss = memref.load(b, ring, [nxt])
                        accumulate_cycles(0, iss, tm1)       # elapsed from issue to the start of the wait (data may already be there)
                        accumulate_cycles(1, iss, te)        # issue to ready: the latency this warp sees for the tile it is about to read
                    nf = load_mma_fragments([nxt], 0)
                if round_at == "mid":
                    nf = emit_mma_step(afr, bfr, mid=lambda nf=nf: round_tf32_fragments(nf))
                else:
                    emit_mma_step(afr, bfr)
                    if round_at == "use":
                        nf = round_tf32_fragments(nf)
                afr, bfr = nf
            if dbg_clock:
                accumulate_cycles(2, tm0, read_cycles())             # whole iteration
            return flatten_fragments(afr, bfr)

        b.for_(c(0), c(K), c(BK), body, iter_args=[(v, int32) for v in load_initial_fragments()])
        nvvm.cp_async_commit_group(b)             # cp.async.wait_all
        nvvm.cp_async_wait_group(b, 0)

    def emit_multistage_pipeline():
        # CUTLASS-style multistage mainloop: the fragments of k-group 0 of the next stage are loaded during the last
        # k-group of this stage (they cross the loop back edge as iter_args), the cp.async of tile i+S-1 is spread
        # over the k-groups, and the wait + barrier sits in the last k-group.
        if dbg_clock:
            reset_cycle_counters()
        if asmcp:
            Ap = memref.extract_aligned_pointer_as_index(b, mA)
            Bp = memref.extract_aligned_pointer_as_index(b, mB)
            Asp = memref.extract_aligned_pointer_as_index(b, As)
            Bsp = memref.extract_aligned_pointer_as_index(b, Bs)
            row_a0 = arith.divui(b, thread_x, CA, index)
            col_a0 = arith.remui(b, thread_x, CA, index)
            kr_b0 = arith.divui(b, thread_x, BN // 4, index)
            col_b0 = arith.remui(b, thread_x, BN // 4, index)
            rows_a = NT // CA
            rows_b = NT // (BN // 4)
            # byte address of this thread's first A / B chunk of tile 0
            pa0_base = arith.addi(b, row0, row_a0, index)
            lda_idx_offset = arith.muli(b, pa0_base, lda_idx, index)
            col_a0_offset = arith.muli(b, col_a0, 4, index)
            pa0_base_2 = arith.addi(b, lda_idx_offset, col_a0_offset, index)
            row0_offset = arith.muli(b, pa0_base_2, 4, index)
            pA0 = arith.addi(b, Ap, row0_offset, index)
            kr_b0_offset = arith.muli(b, kr_b0, ldb_idx, index)
            col_b0_offset = arith.muli(b, col_b0, 4, index)
            pb0_base = arith.addi(b, col0, col_b0_offset, index)
            pb0_base_2 = arith.addi(b, kr_b0_offset, pb0_base, index)
            kr_b0_offset_2 = arith.muli(b, pb0_base_2, 4, index)
            pB0 = arith.addi(b, Bp, kr_b0_offset_2, index)
            a_stage = BM * SA * 4
            b_stage = BK * SB * 4

            def build_ptx_copy_ops(ktv, stage, pa, pb):
                """closures issuing one cp.async (16 B, zero fill past K) per chunk of the tile at k = ktv"""
                ktv_lt = lt(ktv, c(K))
                ktv_selected = arith.select(b, ktv_lt, c(16), c(0), index)
                n32 = arith.cast(b, ktv_selected, int32)
                pa64 = arith.cast(b, pa, int64)
                pb64 = arith.cast(b, pb, int64)
                stage_offset = arith.muli(b, stage, a_stage, index)
                a_base = arith.addi(b, Asp, stage_offset, index)
                stage_offset = arith.muli(b, stage, b_stage, index)
                b_base = arith.addi(b, Bsp, stage_offset, index)

                def emit_cp_async(dst_idx, p64, off_idx):
                    dst_idx_i32 = arith.cast(b, dst_idx, int32)
                    dst = llvm.inttoptr(b, dst_idx_i32, int32, SHARED_PTR)
                    src = llvm.inttoptr(b, p64, int64, GLOBAL_PTR)
                    if off_idx is not None:
                        # the offset is a sign-extended 32-bit value: ptxas can then address [R.64 + UR] instead of
                        # materialising a 64-bit pointer per chunk
                        off_idx_i32 = arith.cast(b, off_idx, int32)
                        off_idx_i64 = arith.extsi(b, off_idx_i32, int32, int64)
                        src = b.gep(src, off_idx_i64)
                    nvvm.cp_async_shared_global(b, dst, src, 16, nvvm.LoadCacheModifierKind.CG, cp_size=n32)

                def copy_a(it):
                    row = arith.addi(b, row_a0, it * rows_a, index) if it else row_a0
                    if swz:
                        col_a0_xor = arith.xori(b, col_a0, a_swizzle_mask(row), index)
                        kcd = arith.muli(b, col_a0_xor, 4, index)
                    else:
                        kcd = arith.muli(b, col_a0, 4, index)
                    row_offset = arith.muli(b, row, SA, index)
                    dst_base = arith.addi(b, row_offset, kcd, index)
                    row_offset_2 = arith.muli(b, dst_base, 4, index)
                    dst = arith.addi(b, a_base, row_offset_2, index)
                    emit_cp_async(dst, pa64, arith.muli(b, lda_idx, it * rows_a * 4, index) if it else None)

                def copy_b(it):
                    kr = arith.addi(b, kr_b0, it * rows_b, index) if it else kr_b0
                    if swz:
                        kr_mod_4 = arith.remui(b, kr, 4, index)
                        kr_offset = arith.muli(b, kr_mod_4, 2, index)
                        col_b0_xor = arith.xori(b, col_b0, kr_offset, index)
                        ncd = arith.muli(b, col_b0_xor, 4, index)
                    else:
                        ncd = arith.muli(b, col_b0, 4, index)
                    kr_offset = arith.muli(b, kr, SB, index)
                    dst_base = arith.addi(b, kr_offset, ncd, index)
                    kr_offset_2 = arith.muli(b, dst_base, 4, index)
                    dst = arith.addi(b, b_base, kr_offset_2, index)
                    emit_cp_async(dst, pb64, arith.muli(b, ldb_idx, it * rows_b * 4, index) if it else None)

                return ([(lambda it=it: copy_a(it)) for it in range(BM * BK // 4 // NT)]
                        + [(lambda it=it: copy_b(it)) for it in range(BK * BN // 4 // NT)])

        last = None
        for s_i in range(stages - 1):
            if asmcp:
                stage_k = c(s_i * BK)
                stage_index = c(s_i)
                stage_a = arith.addi(b, pA0, s_i * BK * 4, index)
                b_offset = arith.muli(b, ldb_idx, s_i * BK * 4, index)
                stage_b = arith.addi(b, pB0, b_offset, index)
                for ch in build_ptx_copy_ops(stage_k, stage_index, stage_a, stage_b):
                    ch()
                nvvm.cp_async_commit_group(b)
            else:
                last = issue_stage_copies(c(s_i * BK), c(s_i))
        if asmcp:
            nvvm.cp_async_wait_group(b, stages - 2)
        else:
            nvgpu.device_async_wait(b, last, num_groups=stages - 2)
        gpu.barrier(b)
        # the stage a tile is read from / written to rotates every iteration: carry it as loop state (cur, nxt, wr) and
        # wrap with a select, instead of recomputing (i / BK) % stages with a 64-bit division by a constant each time
        inits = [(v, int32) for v in load_initial_fragments()] + [(c(0), index), (c(1), index), (c(stages - 1), index)]
        if asmcp:
            inits_items = (arith.addi(b, pA0, (stages - 1) * BK * 4, index), index)
            ldb_idx_offset = arith.muli(b, ldb_idx, (stages - 1) * BK * 4, index)
            inits += [inits_items, (arith.addi(b, pB0, ldb_idx_offset, index), index)]
        nf_ = 4 * MT + 2 * NTL

        def body(kt32, *carry):
            kt = arith.index_castui(b, kt32, int32, index)
            afr, bfr = unflatten_fragments(carry[:nf_])
            cur, nxt, wr = carry[nf_:nf_ + 3]
            tc0 = read_cycles() if dbg_clock else None
            if asmcp:
                kt_index = arith.addi(b, kt, (stages - 1) * BK, index)
                chunks = build_ptx_copy_ops(kt_index, wr, *carry[nf_ + 3:])
            else:
                chunks = build_copy_ops(arith.addi(b, kt, (stages - 1) * BK, index), wr)
            bg = geometry.pipeline.barrier_group if geometry.pipeline.barrier_group is not None else KS - 1   # k-group whose start holds wait + barrier
            per = -(-len(chunks) // (bg + 1))
            toks = []
            for ks in range(KS):
                if ks <= bg:
                    toks += [ch() for ch in (chunks[ks * per:] if ks == bg else chunks[ks * per:(ks + 1) * per])]
                if ks == bg:
                    if asmcp:
                        nvvm.cp_async_commit_group(b)
                    else:
                        grp = nvgpu.device_async_create_group(b, toks)
                    tc1 = read_cycles() if dbg_clock else None
                    if asmcp:
                        nvvm.cp_async_wait_group(b, stages - 2)
                    else:
                        nvgpu.device_async_wait(b, grp, num_groups=stages - 2)   # tile i+1 has landed
                    tcw = read_cycles() if dbg_clock else None
                    gpu.barrier(b)
                    tc2 = read_cycles() if dbg_clock else None
                elif ks == KS - 1:
                    # An early wait precedes the final reads of cur. All warps must finish
                    # those reads before the next iteration can refill that slot.
                    gpu.barrier(b)
                nf = load_mma_fragments([cur], ks + 1) if ks + 1 < KS else load_mma_fragments([nxt], 0)
                if round_at == "mid":
                    nf = emit_mma_step(afr, bfr, mid=lambda nf=nf: round_tf32_fragments(nf))
                else:
                    emit_mma_step(afr, bfr)
                    if round_at == "use":
                        nf = round_tf32_fragments(nf)
                afr, bfr = nf
            if dbg_clock:
                tc3 = read_cycles()
                accumulate_cycles(0, tc0, tc1)       # issue + mma of the first three k-groups
                accumulate_cycles(1, tc1, tcw)       # cp.async wait_group (own copies landed)
                accumulate_cycles(3, tcw, tc2)       # bar.sync (other warps arrived)
                accumulate_cycles(2, tc2, tc3)       # last k-group (first fragments of the next stage + mma)
            out = flatten_fragments(afr, bfr)
            nxt_eq_limit = arith.cmpi(b, ICmp.EQ, nxt, stages - 1, index)
            zero_const = c(0)
            nxt_plus_1 = arith.addi(b, nxt, 1, index)
            nn = arith.select(b, nxt_eq_limit, zero_const, nxt_plus_1, index)
            if asmcp:
                pac, pbc = carry[nf_ + 3:]
                pac_index = arith.addi(b, pac, BK * 4, index)
                ldb_idx_offset = arith.muli(b, ldb_idx, BK * 4, index)
                return out + [nxt, nn, cur, pac_index, arith.addi(b, pbc, ldb_idx_offset, index)]
            return out + [nxt, nn, cur]

        # 32-bit induction variable: a 64-bit one costs a carry add and two compares per iteration
        b.for_(b.i32(0), b.i32(K), b.i32(BK), body, iter_args=inits, ty=int32)

    def emit_async_copy_loop():
        last = None
        for s_i in range(stages - 1):                 # prologue: tiles 0 .. S-2
            last = issue_stage_copies(c(s_i * BK), c(s_i))

        def body(kt):
            it_idx = arith.divui(b, kt, BK, index)
            cur = arith.remui(b, it_idx, stages, index)
            it_idx_index = arith.addi(b, it_idx, stages - 1, index)
            nxt = arith.remui(b, it_idx_index, stages, index)
            nvgpu.device_async_wait(b, last, num_groups=stages - 2)   # tile i has landed
            gpu.barrier(b)        # visible to all; everyone finished the stage we refill next
            if not options.debug_no_copy:
                issue_stage_copies(arith.addi(b, kt, (stages - 1) * BK, index), nxt)
            compute_stage([cur])
        b.for_(c(0), c(K), c(BK), body)

    def emit_synchronous_loop():
        def tile_value(mem, idxs, conds):
            """mem[idxs] rounded to TF32, 0.0 where a condition fails. The value passes b.opaque first: else LLVM moves the rounding
            into the guarded block, right behind its load, where it waits for the load before the next one issues (1.06x)"""
            v = guarded_load(b, mem, idxs, conds, zero)
            if conds:
                v_i32 = arith.bitcast(b, v, float32, int32)
                value_choice = arith.bitcast(b, b.opaque(v_i32), int32, float32)
            else:
                value_choice = v
            return to_tf32(value_choice)

        def body(kt):
            for it in range(BM * BK // NT):                       # A tile -> As[row][k]
                e = arith.addi(b, thread_x, it * NT, index)
                r = arith.divui(b, e, BK, index)
                kc = arith.remui(b, e, BK, index)
                gr = arith.addi(b, row0, r, index)
                gk = arith.addi(b, kt, kc, index)
                cs = ([lt(gr, c(M))] if M % BM else []) + ([lt(gk, c(K))] if K % BK else [])
                memref.store(b, tile_value(mA, [gr, gk], cs), As, [r, kc])
            for it in range(BK * BN // NT):                       # B tile -> Bs[k][col]
                e = arith.addi(b, thread_x, it * NT, index)
                kr = arith.divui(b, e, BN, index)
                nc = arith.remui(b, e, BN, index)
                gk = arith.addi(b, kt, kr, index)
                gn = arith.addi(b, col0, nc, index)
                cs = ([lt(gk, c(K))] if K % BK else []) + ([lt(gn, c(N))] if N % BN else [])
                memref.store(b, tile_value(mB, [gk, gn], cs), Bs, [kr, nc])
            gpu.barrier(b)
            compute_stage([])
            gpu.barrier(b)
        b.for_(c(0), c(K), c(BK), body)

    if mbar:
        emit_mbarrier_pipeline()
    elif ms:
        emit_multistage_pipeline()
    elif staged:
        emit_async_copy_loop()
    else:
        emit_synchronous_loop()

    def store_accumulators():
        # Each m16n8 fragment holds two adjacent columns on each of two rows.
        width = writer.width if writer else 1
        if options.allow_vector_store and not writer and nb is None and not ragged and SK == 1:
            width = max_contiguous_width([(C, 0)], N, contiguous=2)
        for i in range(MT):
            for j in range(NTL):
                for e in range(0, acc_count, width):
                    r, col = output_coords(i, j, e)
                    base = (i * NTL + j) * acc_count + e
                    values = [memref.load(b, acc, [c(base + lane)]) for lane in range(width)]
                    guards = output_bounds(r, col)
                    if writer:
                        offsets = (i * 16 + (e // 2) * 8, j * 8 + e % 2)
                        writer.emit(values, (r, col), offsets, guards)
                    elif width == 2:
                        ty = vector_type(width, float32)
                        packed = vector.from_elements(b, values, ty)
                        vector.store(b, packed, mC, [r, col], ty, alignment=8)
                    elif SK > 1:
                        atomic_add_partial_sum(values[0], r, col, guards)
                    else:
                        guarded_store(b, values[0], mC, [r, col], guards)

    if slices > 1:
        # Drain outstanding copies before reusing their shared-memory ring.
        nvvm.cp_async_wait_group(b, 0)
        gpu.barrier(b)
        ty = scratch_type(slices, registers, threads)
        scratch = (memref.view(b, dyn, c(0), [], ty), ty)
        dyn_bytes = max(dyn_bytes, slices * BM * BN * 4)
        if options.distributed_store:
            _reduce_and_store_four_slices(b, acc, scratch, slice_id, tid, registers, NTL, output_coords, mC)
        else:
            reduce_slices(b, acc, scratch, slice_id, tid, slices, registers, store_accumulators)
    else:
        store_accumulators()

    if dbg_clock and ms:
        gpu.barrier(b)
        z = c(0)
        first_lane_base = arith.addi(b, block_x, block_y, index)
        block_x_eq_z = arith.cmpi(b, ICmp.EQ, first_lane_base, z, index)
        thread_x_mod_32 = arith.remui(b, thread_x, 32, index)
        thread_x_eq_z = arith.cmpi(b, ICmp.EQ, thread_x_mod_32, z, index)
        first_lane = arith.andi(b, block_x_eq_z, thread_x_eq_z, int1)

        def dump():
            wi = arith.divui(b, thread_x, 32, index)
            for slot in range(4):
                dbg_value = memref.load(b, dbg, [c(slot)])
                t32 = arith.cast(b, dbg_value, int32, src=int64)
                t32_f32 = arith.bitcast(b, t32, int32, float32)
                memref.store(b, t32_f32, mC, [wi, c(slot)])
        b.if_(first_lane, dump)

    grid = (GX, GMT, (nb or 1) * partitions * partial_count)
    return MatmulKernel(b.func(name), grid, (NT, 1, 1), dyn_bytes, (K, N) if rtstride else (),
                        split_k=SK, requires_initial_output=accumulate or SK > 1)


def _reduce_and_store_four_slices(b, acc, scratch, slice_id, tid, registers, fragments_n, output_coords, output):
    """Reduce four independent K slices and issue aligned two-column stores."""
    c = b.index
    # Each warp reduces one row half and one of two adjacent m16n8
    # fragments. The four warps together cover the whole output tile.
    for z in range(registers):
        value = memref.load(b, acc, [c(z)])
        memref.store(b, value, scratch, [slice_id, c(z), tid])
    gpu.barrier(b)
    row_delta = arith.muli(b, arith.remui(b, slice_id, 2, index), 8, index)
    col_delta = arith.muli(b, arith.divui(b, slice_id, 2, index), 8, index)
    for z in range(0, registers, 8):
        i, j = divmod(z // 4, fragments_n)
        r, col = output_coords(i, j, 0)
        start = arith.addi(b, arith.muli(b, slice_id, 2, index), z, index)
        values = []
        for lane in range(2):
            pos = arith.addi(b, start, lane, index)
            terms = [memref.load(b, scratch, [c(part), pos, tid]) for part in range(4)]
            value = terms[0]
            for other in terms[1:]:
                value = arith.addf(b, value, other, float32)
            values.append(value)
        indices = [arith.addi(b, r, row_delta, index), arith.addi(b, col, col_delta, index)]
        vector.store(b, vector.from_elements(b, values, float32x2), output, indices, float32x2, alignment=8)
