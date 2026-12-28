"""BF16 MLA projection with FP32 accumulation in ascending K order."""
from aic.core.codegen.dtypes import llvm_struct, F32X4_STRUCT, GLOBAL_PTR, I32X4_STRUCT, SHARED_PTR, bfloat16, float32, int32, int32x4, int64
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.nvgpu.common.memory import byte_offset
from aic.core.codegen.nvgpu.sm100.mla.fusion import rotate_in_place
from aic.core.codegen.nvgpu.sm100.mla.sigmoid_gate_quant import gate_quant_vector
from aic.core.codegen.packing import words
from aic.core.dialects import arith, llvm, nvvm
from aic.core.dialects.arith import ICmp


def emit_bmm(plan, name="mla_bmm_kc"):
    b = KernelBuilder([GLOBAL_PTR] * (5 if plan.rope else 3))
    # The last column block of each head is reserved for rotation when enabled.
    thread_x = b.read_thread_x()
    block_x = b.read_block_x()
    block_y = b.read_block_y()

    def wait():
        nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)

    # Standalone projections and Postmix must wait for both inputs.
    wait_first = plan.postmix or plan.direct_x or plan.rope
    if wait_first:
        wait()

    def project():
        _project(b, plan, thread_x, block_x, block_y, None if wait_first else wait)

    if plan.rope:
        # A separate CTA per head rotates the disjoint suffix concurrently with the MMA tiles.
        def rotate():
            _rotate_query(b, b.args[0], *b.args[3:], block_y, thread_x, plan)

        b.if_(arith.cmpi(b, ICmp.EQ, block_x, plan.grid[0] - 1, int32), rotate, project)
    else:
        project()
    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)
    return name, b.func(name, max_threads=plan.block[0])


def _warp_tile(b, warp_id, row, plan):
    """Map paired warps to one column tile with disjoint eight-row halves."""
    if not plan.split_rows:
        return warp_id, row
    half = arith.andi(b, warp_id, 1, int32)
    return arith.shrui(b, warp_id, 1, int32), arith.addi(b, row, arith.shli(b, half, 3, int32), int32)


def _project(b, plan, thread_x, block_x, block_y, before_x):
    T, NC = plan.problem.tokens, plan.nc
    OH, OS, _ = plan.output_stride
    X, Wt, OUT = b.args[:3]
    off = lambda *terms: _off(b, terms)
    warp_id = arith.shrui(b, thread_x, 5, int32)
    lane_id = arith.andi(b, thread_x, 31, int32)
    lane_group = arith.shrui(b, lane_id, 2, int32)
    lane_in_group = arith.andi(b, lane_id, 3, int32)
    smem = b.smem_ptr(plan.smem)
    acc = bmm_tile(b, smem, X, Wt, thread_x, block_y, block_x, plan, before_x)
    GR = len(acc)
    # Each four-lane group covers two columns eight apart. Each lane writes two adjacent tokens.
    t0 = arith.shli(b, lane_in_group, 1, int32)
    warp_id, t0 = _warp_tile(b, warp_id, t0, plan)
    frags = [(t0, 0), (arith.addi(b, t0, 1, int32), 0), (t0, 8), (arith.addi(b, t0, 1, int32), 8)]

    tile_col = arith.muli(b, block_x, NC, int32)
    warp_col_offset = arith.shli(b, warp_id, 4, int32)
    warp_col = arith.addi(b, tile_col, warp_col_offset, int32)
    output_col = arith.addi(b, warp_col, lane_group, int32)
    oa_off = off((block_y, OH * 2), (output_col, 2))
    oa = b.gep(OUT, oa_off)
    for gr in range(GR):
        for ci, (tr, nadd) in enumerate(frags):
            tk = arith.addi(b, tr, 8 * gr, int32)

            def emit_st(gr=gr, ci=ci, tk=tk, nadd=nadd):
                acc_bf16 = arith.truncf(b, acc[gr][ci], float32, bfloat16)
                value_off = off((tk, OS * 2))
                oa_ptr = b.gep(oa, value_off)
                return b.st(acc_bf16, oa_ptr, bfloat16, offset=nadd * 2, alignment=2)

            if plan.split_rows:
                emit_st()
            else:
                b.if_(arith.cmpi(b, ICmp.ULT, tk, T, int32), emit_st)


def _rotate_query(b, query, table, positions, head, tid, plan):
    p = plan.problem
    vectors = plan.rotary_vectors
    token = arith.shrui(b, tid, vectors.bit_length() - 1, int32)
    valid = arith.cmpi(b, ICmp.ULT, tid, p.tokens * vectors, int32)

    def rotate():
        lane = arith.andi(b, tid, vectors - 1, int32)
        pos = b.ld(b.gep(positions, byte_offset(b, token, 8)), int64, alignment=8)
        pitch = 2 * p.head_stride
        row = _off(b, [(token, p.heads * pitch), (head, pitch), (lane, 16)])
        ptr = b.gep(query, arith.addi(b, row, 2 * p.k, int64))
        rotate_in_place(b, ptr, table, pos, byte_offset(b, lane, 16))

    b.if_(valid, rotate)


def bmm_tile(b, smem, X, Wt, thread_x, block_y, block_x, plan, before_x=None):
    """The mma chain of one tile (head block_y, columns block_x * NC ..): the weight tile [K][NC] to shared memory with cp.async (one commit group per plan.chunk k
    rows, row pitch 2 NC + 16), the B fragments from X (tokens >= T zero), per 16 k one ldmatrix.x4.trans and the mma.sync of each token group;
    before_x() runs between the weight copies and the X loads. Returns the f32 accumulators acc[token group][4]."""
    p = plan.problem
    T, K, NC = p.tokens, p.k, plan.nc
    XS, XH = p.heads * p.head_stride, p.head_stride
    if plan.postmix:
        XS, XH = p.k, 0
    WB, WK = p.k * p.n, p.n
    if plan.head_major:
        # Gathered attention is [64, tokens, 256]. Block y selects the token.
        WB, WK = p.n, p.heads * p.n
    GR = 1 if plan.split_rows else -(-T // 8)                                      # groups of 8 tokens (the B operand of one MMA)
    KS = K // 16
    PITCH = NC * 2 + 16
    THREADS = plan.block[0]
    VPR = NC // 8                                        # 16 byte vectors per k row
    per_chunk = plan.chunk * VPR // THREADS                   # cp.async per thread and chunk
    nchunks = K // plan.chunk
    i32 = b.i32
    f = b.f32
    off = lambda *terms: _off(b, terms)
    sh = lambda offset: b.gep(smem, offset, int32, pointer_type=SHARED_PTR)
    warp_id = arith.shrui(b, thread_x, 5, int32)
    lane_id = arith.andi(b, thread_x, 31, int32)
    lane_group = arith.shrui(b, lane_id, 2, int32)
    lane_in_group = arith.andi(b, lane_id, 3, int32)
    warp_id, lane_group = _warp_tile(b, warp_id, lane_group, plan)
    x_pitch = plan.x_pitch
    if x_pitch:
        base = K * PITCH
        # The first weight wait and barrier cover X too. One lane owns one 16-byte vector.
        if not plan.matrix_x:
            def copy_vectors():
                source = b.gep(X, off((block_y, XH * 2), (thread_x, 16)))
                for row in range(T):
                    src = b.gep(source, row * XS * 2)
                    dst = sh(arith.addi(b, arith.shli(b, thread_x, 4, int32), base + row * x_pitch, int32))
                    nvvm.cp_async_shared_global(b, dst, src, 16, nvvm.LoadCacheModifierKind.CG)

            if THREADS > K // 8:
                b.if_(arith.cmpi(b, ICmp.ULT, thread_x, K // 8, int32), copy_vectors)
            else:
                copy_vectors()
        else:
            # One warp per KC row. Only the first 24 lanes own a vector.
            def copy_rows():
                for start in range(0, T, THREADS // 32):
                    token = arith.addi(b, warp_id, start, int32)

                    def copy_row(token=token):
                        src = b.gep(X, off((block_y, XH * 2), (token, XS * 2), (lane_id, 16)))
                        pos = arith.addi(b, arith.muli(b, token, x_pitch, int32), arith.shli(b, lane_id, 4, int32), int32)
                        dst = sh(arith.addi(b, pos, base, int32))
                        nvvm.cp_async_shared_global(b, dst, src, 16, nvvm.LoadCacheModifierKind.CG)

                    if start + THREADS // 32 <= T:
                        copy_row()
                    else:
                        b.if_(arith.cmpi(b, ICmp.ULT, token, T, int32), copy_row)

            b.if_(arith.cmpi(b, ICmp.ULT, lane_id, K // 8, int32), copy_rows)
    for c_ in range(nchunks):
        for i in range(per_chunk):
            vv = arith.addi(b, thread_x, THREADS * (c_ * per_chunk + i), int32)
            row = arith.shrui(b, vv, i32(VPR.bit_length() - 1), int32)
            cv = arith.andi(b, vv, VPR - 1, int32)
            src_off = off((block_y, WB * 2), (row, WK * 2), (block_x, NC * 2), (cv, 16))
            src = b.gep(Wt, src_off)
            row_offset = arith.muli(b, row, PITCH, int32)
            cv_scaled = arith.shli(b, cv, 4, int32)
            row_index = arith.addi(b, row_offset, cv_scaled, int32)
            row_ptr = sh(row_index)
            nvvm.cp_async_shared_global(b, row_ptr, src, 16, nvvm.LoadCacheModifierKind.CG)
        nvvm.cp_async_commit_group(b)
    if before_x:
        before_x()
    # B fragments: b0 = x[lane_group][k0 + 2 lane_in_group .. +1], b1 = x[lane_group][k0 + 2 lane_in_group + 8 .. +1]
    matrix_x = plan.matrix_x
    row = arith.andi(b, lane_id, 7, int32) if matrix_x else lane_group
    if plan.direct_x and T < 8:
        # Inactive MMA columns are never stored. Reuse a valid input row.
        row = arith.select(b, arith.cmpi(b, ICmp.ULT, row, T, int32), row, i32(0), int32)
    if x_pitch:
        col = (arith.shli(b, arith.andi(b, lane_id, 8, int32), 1, int32)
               if matrix_x else arith.shli(b, lane_in_group, 2, int32))
        pos = arith.addi(b, arith.muli(b, row, x_pitch, int32), col, int32)
        ptr = sh(arith.addi(b, pos, base, int32))
    else:
        xa_off = off((row, XS * 2), (block_y, XH * 2), (lane_in_group, 4))
        xa = b.gep(X, xa_off)

    def load_b_fragment(ks, gr, d):
        if x_pitch:
            return b.ld(ptr, int32, offset=ks * 32 + d, alignment=4, pointer_type=SHARED_PTR)
        xa_ptr = b.gep(xa, ks * 32 + d + gr * 8 * XS * 2)
        if plan.direct_x:
            return b.ld(xa_ptr, int32, alignment=4)
        valid_token = arith.cmpi(b, ICmp.ULT, lane_group, T - 8 * gr, int32)
        return b.ld_if(valid_token, xa_ptr)

    def fragments(ks):
        if matrix_x:
            ty = llvm_struct(int32, count=2)
            src = b.gep(ptr, ks * 32, pointer_type=SHARED_PTR)
            pair = nvvm.ldmatrix(b, src, 2, nvvm.MMALayout.ROW, (8, 8), nvvm.LdStMatrixEltType.B16, ty)
            return [[llvm.extractvalue(b, pair, [i], ty) for i in range(2)]]
        return [[load_b_fragment(ks, gr, d) for d in (0, 16)] for gr in range(GR)]

    bf = [] if x_pitch else [fragments(ks) for ks in range(KS)]
    # ldmatrix addresses: matrix q = lane >> 3 (k offset (q >> 1) * 8, n offset (q & 1) * 8), row (lane & 7)
    q = arith.shrui(b, lane_id, 3, int32)
    lane_masked = arith.andi(b, lane_id, 7, int32)
    q_high = arith.shrui(b, q, 1, int32)
    q_scaled = arith.shli(b, q_high, 3, int32)
    lrow = arith.addi(b, lane_masked, q_scaled, int32)
    lrow_offset = arith.muli(b, lrow, PITCH, int32)
    q_masked = arith.andi(b, q, 1, int32)
    q_scaled = arith.shli(b, q_masked, 4, int32)
    la_base = arith.addi(b, lrow_offset, q_scaled, int32)
    warp_byte_offset = arith.shli(b, warp_id, 5, int32)
    la_base_2 = arith.addi(b, la_base, warp_byte_offset, int32)
    la = sh(la_base_2)
    acc = [[f(0.0)] * 4 for _ in range(GR)]
    per = plan.chunk // 16
    for c_ in range(nchunks):
        nvvm.cp_async_wait_group(b, nchunks - 1 - c_)
        nvvm.barrier(b)
        for ks in range(c_ * per, (c_ + 1) * per):
            if x_pitch:
                bf.append(fragments(ks))
            la_ptr = b.gep(la, ks * 16 * PITCH, pointer_type=SHARED_PTR)
            frag = nvvm.ldmatrix(b, la_ptr, 4, nvvm.MMALayout.COL, (8, 8), nvvm.LdStMatrixEltType.B16, I32X4_STRUCT)
            a4 = [llvm.extractvalue(b, frag, [k], I32X4_STRUCT) for k in range(4)]
            for gr in range(GR):
                d = nvvm.mma_sync(b, a4, bf[ks][gr], acc[gr], int32, int32, float32, F32X4_STRUCT, (16, 8, 16), nvvm.MMALayout.ROW,
                                  nvvm.MMALayout.COL, a_ptx_type=nvvm.MMATypes.BF16, b_ptx_type=nvvm.MMATypes.BF16)
                acc[gr] = [llvm.extractvalue(b, d, [k], F32X4_STRUCT) for k in range(4)]
    return acc


def _off(b, terms):
    """the i64 sum of index * bytes over the (i32 index, bytes) terms"""

    return _sum(b, [byte_offset(b, v, n) for v, n in terms])


def _sum(b, terms):
    total = terms[0]
    for t in terms[1:]:
        total = arith.addi(b, total, t, int64)
    return total


def emit_postmix_gate(plan):
    """Transpose the MMA fragments through shared memory into quantization groups."""
    b = KernelBuilder([GLOBAL_PTR] * (5 if plan.head_major else 6))
    mix, attention, gate, *outputs, codes, scales = b.args
    tid, tile, token = b.read_thread_x(), b.read_block_x(), b.read_block_y()
    smem = b.smem_ptr(plan.smem)
    pitch = plan.gate_pitch
    scratch = b.gep(smem, plan.gate_offset, pointer_type=SHARED_PTR)
    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)
    vectors = plan.gate_vectors
    head = arith.shrui(b, tid, vectors.bit_length() - 1, int32)
    vec = arith.andi(b, tid, vectors - 1, int32)
    row = arith.addi(b, arith.muli(b, token, plan.problem.tokens, int32), head, int32)
    col = arith.addi(b, arith.muli(b, tile, vectors, int32), vec, int32)
    index = arith.addi(b, arith.muli(b, row, plan.problem.n // 8, int32), col, int32)
    logits = b.ld(b.gep(gate, byte_offset(b, index, 16)), int32x4, alignment=16)
    acc = bmm_tile(b, smem, mix, attention, tid, token, tile, plan)
    warp = arith.shrui(b, tid, 5, int32)
    group = arith.andi(b, arith.shrui(b, tid, 2, int32), 7, int32)
    pair = arith.andi(b, tid, 3, int32)
    base = _off(b, [(warp, 32), (group, 2), (pair, 2 * pitch)])
    ptr = b.gep(scratch, base, pointer_type=SHARED_PTR)
    for gr, fragment in enumerate(acc):
        for i, value in enumerate(fragment):
            offset = (8 * gr + i % 2) * pitch + (i // 2) * 16
            rounded = arith.truncf(b, value, float32, bfloat16)
            b.st(rounded, ptr, bfloat16, offset=offset, alignment=2, pointer_type=SHARED_PTR)
    nvvm.barrier(b)
    addr = b.gep(scratch, _off(b, [(head, pitch), (vec, 16)]), pointer_type=SHARED_PTR)
    values = b.ld(addr, int32x4, alignment=16, pointer_type=SHARED_PTR)
    if outputs:
        b.st(values, b.gep(outputs[0], byte_offset(b, index, 16)), int32x4, alignment=16)
    gate_quant_vector(b, words(b, values), words(b, logits), index, codes, scales)
    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)
    name = "mla_postmix_gate_quant" if plan.head_major else "mla_mix_outputs"
    return name, b.func(name, max_threads=plan.block[0])
