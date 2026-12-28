"""FP32 SIMT emission for a tiled matmul plan."""

from aic.core.codegen.dtypes import PRIVATE, WORKGROUP, float32, float32x4, index, memref_type
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.nvgpu.matmul.common.access import guarded_load, guarded_store
from aic.core.dialects import arith, gpu, memref, nvgpu, vector
from aic.core.dialects.arith import ICmp
from aic.core.errors import PolyUnsupported

from ..common.sliced_k import reduce_slices, scratch_type
from ..common.split_k import partition_views, validate_partition_binding
from ..kernel import MatmulKernel
from .plan import SimtPlan


def emit(plan, name, *, accumulate=False, epilogue=None, arrays=(), batch=None, partial_count=1):
    if not isinstance(plan, SimtPlan) or batch is not None:
        raise PolyUnsupported("SIMT expects a single matrix product with a lowered thread tile")
    geometry = plan.geometry
    M, N, K = geometry.compute_shape
    BM, BN, BK = geometry.tiling.block
    RM, RN = geometry.tiling.thread
    TY, TX = geometry.tiling.partitions(geometry.tiling.thread)
    orient = geometry.layout.orient
    slices = geometry.tiling.k_slices
    if slices > 1 and accumulate:
        raise PolyUnsupported("sliced K requires zero-initialized accumulators")
    packed = geometry.pipeline.vector_load
    if packed and (M % BM or N % BN) and (epilogue is not None or accumulate):
        raise PolyUnsupported("SIMT vector loads need standalone tail stores")
    direct_a = plan.schedule is not None and plan.schedule.peel_tail
    uneven = partial_count == 7
    validate_partition_binding(plan, partial_count, arrays, accumulate, batch, epilogue,
                               absolute_k=uneven, peel_tail=direct_a, vector_inputs=packed)
    a_shape = arrays[0].shape if direct_a else None
    NT = TX * TY * slices
    SA, SB = plan.smem_layout.strides(geometry.tiling.block)
    tas = memref_type((BK, SA), float32, WORKGROUP)
    tbs = memref_type((BK, SB), float32, WORKGROUP)
    tacc = memref_type(RM * RN, float32, PRIVATE)
    dbuf = geometry.pipeline.stages == 2
    cpasync = geometry.pipeline.async_copy
    if arrays:
        args = [array.mr() for array in arrays]
    else:
        args = [memref_type(shape, float32) for shape in plan.problem.buffer_shapes]
    workgroup = [tas, tbs] * geometry.pipeline.stages
    if slices > 1:
        workgroup.append(scratch_type(slices, RM * RN, TX * TY))
    b = KernelBuilder(args, workgroup=workgroup, private=[tacc])
    mA, mB, mC = zip(b.args[:3], b.arg_types[:3])
    if partial_count > 1:
        mA, mB, mC = partition_views(b, (mA, mB, mC), M, N, K, partial_count,
                                     a_shape=a_shape, absolute_k=uneven)
    mA, mB = orient(mA, mB)
    ta, tb = mA[1], mB[1]
    writer = epilogue.bind(b, b.bind_arrays(arrays), plan.column_group or plan.output_tile[1]) if epilogue else None
    tiles = list(zip(b.workgroup, b.workgroup_types))[:2 * geometry.pipeline.stages]
    As = tiles[0::2]
    Bs = tiles[1::2]      # per shared buffer
    acc = (b.private[0], tacc)
    c = b.index
    zero = b.f32(0.0)

    block_x = b.block_x_index()
    block_y = b.block_y_index()
    group = geometry.distribution.group_m
    if group > 1:
        cols = geometry.grid[0]
        row_start = arith.muli(b, block_y, cols, index)
        pid = arith.addi(b, row_start, block_x, index)
        group_id = arith.divui(b, pid, group * cols, index)
        first_row = arith.muli(b, group_id, group, index)
        row_in_group = arith.remui(b, pid, group, index)
        block_y = arith.addi(b, first_row, row_in_group, index)
        col_id = arith.divui(b, pid, group, index)
        block_x = arith.remui(b, col_id, cols, index)
    thread_x = b.thread_x_index()
    thread_y = b.thread_y_index()
    thread_y_offset = arith.muli(b, thread_y, TX, index)
    thread_id = arith.addi(b, thread_y_offset, thread_x, index)
    if slices > 1:
        slice_id = arith.divui(b, thread_y, TY, index)
        thread_y = arith.remui(b, thread_y, TY, index)
        tid = arith.remui(b, thread_id, TX * TY, index)
        k_start = arith.muli(b, slice_id, BK // slices, index)
    row0 = arith.muli(b, block_y, BM, index)   # block origin along y
    col0 = arith.muli(b, block_x, BN, index)   # block origin along x
    trow = arith.muli(b, thread_y, RM, index)
    tcol = arith.muli(b, thread_x, plan.column_group or RN, index)
    lt = lambda u, v: arith.cmpi(b, ICmp.SLT, u, v, index)

    def out_pos(i, j):
        r_base = arith.addi(b, row0, trow, index)
        r = arith.addi(b, r_base, i, index)
        cc_base = arith.addi(b, col0, tcol, index)
        cc = arith.addi(b, cc_base, c(plan.column_offset(j)), index)
        guards = orient(lt(r, c(M)) if M % BM else None, lt(cc, c(N)) if N % BN else None)
        return orient(r, cc), guards

    # Standalone mm has no preceding fill kernel.
    for i in range(RM):
        for j in range(RN):
            initial = zero
            if accumulate:
                indices, conds = out_pos(i, j)
                initial = guarded_load(b, mC, indices, conds, zero)
            memref.store(b, initial, acc, [c(i * RN + j)])

    stage_a_ahead = plan.schedule.stage_a_ahead if plan.schedule else 0
    vec4 = float32x4
    a_width, b_width = plan.load_widths
    a_idx = []                             # tile-fill indices do not depend on kt
    for it in range(0 if packed else BM * BK // NT):        # A tile -> As[k][row] (transposed)
        e = arith.addi(b, thread_id, it * NT, index)
        r, kc = orient(arith.divui(b, e, a_width, index), arith.remui(b, e, a_width, index))
        a_idx.append((r, kc, arith.addi(b, row0, r, index)))
    b_idx = []
    for it in range(0 if packed else BK * BN // NT):        # B tile -> Bs[k][col]
        e = arith.addi(b, thread_id, it * NT, index)
        kr, nc = orient(arith.divui(b, e, b_width, index), arith.remui(b, e, b_width, index))
        if plan.smem_layout.permute_b:
            txc = arith.divui(b, nc, RN, index)
            jc = arith.remui(b, nc, RN, index)
            half = arith.divui(b, jc, 4, index)
            lo = arith.remui(b, jc, 4, index)
            half_offset = arith.muli(b, half, TX * 4, index)
            txc_offset = arith.muli(b, txc, 4, index)
            pos_base = arith.addi(b, half_offset, txc_offset, index)
            pos = arith.addi(b, pos_base, lo, index)
        else:
            pos = nc
        b_idx.append((kr, pos, arith.addi(b, col0, nc, index)))

    def load_packed(buf, ktv):
        def chunks(rows, cols):
            for it in range(rows * cols // (4 * NT)):
                e = arith.addi(b, thread_id, it * NT, index)
                row = arith.divui(b, e, cols // 4, index)
                chunk = arith.remui(b, e, cols // 4, index)
                yield row, arith.muli(b, chunk, 4, index)

        ra, rb = [], []
        if direct_a:
            # Odd row strides preclude vector loads. Give each thread contiguous
            # scalars and redirect discarded rows to the last valid row.
            span = BM * BK // NT
            start = arith.muli(b, thread_id, span, index)
            for i in range(span):
                pos = arith.addi(b, start, i, index)
                r = arith.divui(b, pos, BK, index)
                kc = arith.remui(b, pos, BK, index)
                row = arith.minui(b, arith.addi(b, row0, r, index), a_shape[0] - 1, index)
                ra.append((kc, r, memref.load(b, mA, [row, arith.addi(b, ktv, kc, index)])))
        else:
            for r, kc in chunks(BM, BK):
                row = arith.addi(b, row0, r, index)
                if M % BM:
                    row = arith.minui(b, row, M - 1, index)
                v = vector.load(b, mA, [row, arith.addi(b, ktv, kc, index)], vec4, alignment=16)
                for i in range(4):
                    ra.append((arith.addi(b, kc, i, index), r, vector.extract(b, v, [i], vec4, float32)))
        # A needs a transpose. B can go straight into the next shared tile.
        copies = []
        for kr, nc in chunks(BK, BN):
            col = arith.addi(b, col0, nc, index)
            if N % BN:
                col = arith.minui(b, col, N - 4, index)  # Redirect discarded columns to a valid aligned vector.
            src = [arith.addi(b, ktv, kr, index), col]
            if geometry.pipeline.async_b:
                copies.append(nvgpu.device_async_copy(b, mB[0], src, Bs[buf][0], [kr, nc], 4, tb, tbs, bypass_l1=True))
                continue
            v = vector.load(b, mB, src, vec4, alignment=16)
            for i in range(4):
                rb.append((kr, arith.addi(b, nc, i, index), vector.extract(b, v, [i], vec4, float32)))
        return ra, rb, nvgpu.device_async_create_group(b, copies) if copies else None

    def load_tiles(buf, ktv, always_guard_k):
        if packed:
            return load_packed(buf, ktv)
        regs_a = []
        regs_b = []
        for r, kc, gr in a_idx:
            gk = arith.addi(b, ktv, kc, index)
            conds = []
            if M % BM:
                conds.append(lt(gr, c(M)))
            if K % BK or always_guard_k:
                conds.append(lt(gk, c(K)))
            regs_a.append(guarded_load(b, mA, orient(gr, gk), conds, zero))
        for kr, pos, gn in b_idx:
            gk = arith.addi(b, ktv, kr, index)
            conds = []
            if K % BK or always_guard_k:
                conds.append(lt(gk, c(K)))
            if N % BN:
                conds.append(lt(gn, c(N)))
            regs_b.append(guarded_load(b, mB, orient(gk, gn), conds, zero))
        return regs_a, regs_b, None

    def store_tiles(buf, regs_a, regs_b, group):
        if packed:
            for coords, tile in ((regs_a, As[buf]), (regs_b, Bs[buf])):
                for x, y, value in coords:
                    memref.store(b, value, tile, [x, y])
            if group is not None:
                nvgpu.device_async_wait(b, group, num_groups=0)
            return
        for (r, kc, _), v in zip(a_idx, regs_a):
            memref.store(b, v, As[buf], [kc, r])
        for (kr, pos, _), v in zip(b_idx, regs_b):
            memref.store(b, v, Bs[buf], [kr, pos])

    # XOR only permutes instruction order. Operand and accumulator indices move together.
    rows, cols = plan.fma_group or RM, plan.fma_group or RN
    fma_order = [(i, j ^ geometry.pipeline.odd_row_xor if i & 1 else j)
                 for r in range(0, RM, rows) for col in range(0, RN, cols)
                 for i in range(r, r + rows) for j in range(col, col + cols)]

    def operands(buf, kk):
        k_idx = arith.addi(b, k_start, kk, index) if slices > 1 else c(kk)

        def compute_av(i):
            av_base = arith.addi(b, trow, i, index)
            return memref.load(b, As[buf], [k_idx, av_base])

        av = [compute_av(i) for i in range(RM)]
        bv = []
        for j in range(RN):
            if plan.smem_layout.permute_b:
                thread_x_offset = arith.muli(b, thread_x, 4, index)
                p = arith.addi(b, thread_x_offset, j // 4 * TX * 4 + j % 4, index)
            else:
                p = arith.addi(b, tcol, c(plan.column_offset(j)), index)
            bv.append(memref.load(b, Bs[buf], [k_idx, p]))
        return av, bv

    def compute(buf, prefetched=None):
        steps = BK // slices
        # Read the next K fragment before issuing the current FMAs. Publish
        # the other buffer early so the last three updates can hide the wait.
        ahead = geometry.pipeline.fragment_prefetch
        if ahead:
            pending = operands(buf, 0)
        for kk in range(steps):
            if ahead:
                av, bv = pending
                if kk + 1 < steps:
                    pending = operands(buf, kk + 1)
                if kk == steps - 3:
                    store_tiles(1 - buf, *prefetched)
            else:
                av, bv = operands(buf, kk)
            if stage_a_ahead and kk == steps - stage_a_ahead:
                # Only A uses registers. B remains in flight until the buffer swap.
                store_tiles(1 - buf, prefetched[0], (), None)
            if plan.update_row_pairs:
                plan.update_row_pairs(b, acc, av, bv)
                continue
            for i, j in fma_order:
                pr = arith.mulf(b, av[i], bv[j], float32, fastmath=arith.FastMathFlags.CONTRACT)
                ac = c(i * RN + j)
                acc_value = memref.load(b, acc, [ac])
                pr_sum = arith.addf(b, acc_value, pr, float32, fastmath=arith.FastMathFlags.CONTRACT)
                memref.store(b, pr_sum, acc, [ac])

    def issue_copies(ktv, buf):
        """cp.async every tile element of tile `ktv` into shared buffer `buf`; zero-fill OOB."""
        toks = []
        for r, kc, gr in a_idx:
            gk = arith.addi(b, ktv, kc, index)
            conds = [lt(gk, c(K))]
            if M % BM:
                conds.append(lt(gr, c(M)))
            conds_all_of = arith.all_of(b, conds)
            n = arith.select(b, conds_all_of, c(1), c(0), index)
            toks.append(nvgpu.device_async_copy(b, mA[0], orient(gr, gk), As[buf][0], [kc, r], 1, ta, tas, src_elements=n))
        for kr, pos, gn in b_idx:
            gk = arith.addi(b, ktv, kr, index)
            conds = [lt(gk, c(K))]
            if N % BN:
                conds.append(lt(gn, c(N)))
            conds_all_of = arith.all_of(b, conds)
            n = arith.select(b, conds_all_of, c(1), c(0), index)
            toks.append(nvgpu.device_async_copy(b, mB[0], orient(gk, gn), Bs[buf][0], [kr, pos], 1, tb, tbs, src_elements=n))
        return nvgpu.device_async_create_group(b, toks)

    if cpasync:
        nvgpu.device_async_wait(b, issue_copies(c(0), 0), num_groups=0)
        gpu.barrier(b)

        def k_step(kt):
            for buf in (0, 1):
                grp = issue_copies(arith.addi(b, kt, (buf + 1) * BK, index), 1 - buf)      # in flight while we compute
                compute(buf)
                nvgpu.device_async_wait(b, grp, num_groups=0)
                gpu.barrier(b)
        b.for_(c(0), c(K), c(2 * BK), k_step)
    elif not dbuf:
        def k_step(kt):
            store_tiles(0, *load_tiles(0, kt, False))
            gpu.barrier(b)
            compute(0)
            gpu.barrier(b)
        b.for_(c(0), c(K), c(BK), k_step)
    else:
        start, stop = c(0), c(K)
        if plan.final_single:
            # The final pair prefetches [992, 1000) into buffer zero.
            z = b.block_z_index()
            start = arith.muli(b, z, 144, index)
            last = arith.cmpi(b, ICmp.EQ, z, partial_count - 1, index)
            stop = arith.select(b, last, c(K - BK), arith.addi(b, start, 144, index), index)
        elif uneven:
            # Four long planes first, then three short ones. Keep the final
            # speculative load in bounds via the full-K power-of-two mask.
            z = b.block_z_index()
            long_count = arith.minui(b, z, 4, index)
            short_count = arith.subi(b, z, long_count, index)
            start = arith.addi(b, arith.muli(b, long_count, 160, index),
                               arith.muli(b, short_count, 128, index), index)
            extent = arith.select(b, lt(z, c(4)), c(160), c(128), index)
            stop = arith.addi(b, start, extent, index)
        store_tiles(0, *load_tiles(0, start, False))
        gpu.barrier(b)

        def k_step(kt):
            for buf in (0, 1):
                next_k = arith.addi(b, kt, (buf + 1) * BK, index)
                # Redirect the unused final prefetch to tile zero instead of guarding each load.
                power_of_two = K > 0 and K & (K - 1) == 0
                wrap = geometry.pipeline.wrap_prefetch
                if wrap and buf == 1:
                    if power_of_two:
                        next_k = arith.andi(b, next_k, K - 1, index)
                    else:
                        next_k = arith.select(b, arith.cmpi(b, ICmp.EQ, next_k, K, index), c(0), next_k, index)
                prefetched = load_tiles(1 - buf, next_k, not wrap)
                compute(buf, prefetched)
                if stage_a_ahead:
                    nvgpu.device_async_wait(b, prefetched[2], num_groups=0)
                elif not geometry.pipeline.fragment_prefetch:
                    store_tiles(1 - buf, *prefetched)
                gpu.barrier(b)
        b.for_(start, stop, c(2 * BK), k_step)
        if plan.final_single:
            # Drain the last tile without prefetching past K.
            b.if_(last, lambda: compute(0))

    def writeback():
        # Standalone dense outputs can store each contiguous four-column group at once.
        vector_store = (writer is None and packed and plan.update_row_pairs is not None
                        and plan.column_group == 4 and (not arrays or (arrays[2].align >= 16 and arrays[2].plain_f32())))
        width = writer.width if writer else (4 if vector_store else 1)
        for offsets, lanes in plan.output_groups(width):
            indices, guards = out_pos(*orient(*offsets))
            values = [memref.load(b, acc, [c(lane)]) for lane in lanes]
            if writer:
                writer.emit(values, indices, offsets, guards)
            elif vector_store:
                data = vector.from_elements(b, values, vec4)
                if M % BM or N % BN:
                    valid = arith.all_of(b, guards)
                    b.if_(valid, lambda: vector.store(b, data, mC, indices, vec4, alignment=16))
                else:
                    vector.store(b, data, mC, indices, vec4, alignment=16)
            else:
                guarded_store(b, values[0], mC, indices, guards)

    if slices > 1:
        scratch = (b.workgroup[-1], workgroup[-1])
        reduce_slices(b, acc, scratch, slice_id, tid, slices, RM * RN, writeback)
    else:
        writeback()

    # A 168-register ceiling preserves six resident 64-thread blocks on B200.
    # The taller peeled tile doubles each thread's accumulator footprint.
    register_limit = (224 if BM == 64 else 168) if uneven and direct_a else None
    kernel = b.func(name, max_registers=register_limit)
    return MatmulKernel(kernel, (*geometry.grid[:2], partial_count), (TX, TY * slices, 1),
                        requires_initial_output=accumulate)
