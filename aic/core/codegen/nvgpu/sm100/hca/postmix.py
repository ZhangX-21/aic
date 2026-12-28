"""aic version of HALOps' `vha_postmix_quant` (csrc/kernel/mla/vha_postmix_quant.cu), bit for bit including the scales and the padding of the scale tensor.
o [T, 64, 512] bf16 (all heads) -> mix [64, 64] on the tensor cores (mma.sync m16n8k16 bf16, fp32 accumulation, k in 4 steps) -> bf16 -> mxfp8 groups of 32 columns.
The library is compiled with --use_fast_math, so log2f / exp2f / division are lg2.approx.ftz / ex2.approx.ftz / div.approx.ftz (reference PTX: tests/modules/hca/ref_ptx/vha_postmix_quant.ptx).
One item = (token, 128 column quarter of every head); standalone visits the rotary quarter first. The last quarter gets the inverse rope on its last 64 columns. 128 threads; warp w owns
heads 16 w .. 16 w + 15 (the m16 band). Differences with the library that do not change a bit: the tile is loaded with plain loads instead of cp.async double buffering."""
from aic.core.codegen.dtypes import (
    F32X4_STRUCT, GLOBAL_PTR, I32X4_STRUCT, SHARED_PTR, bfloat16x2, float32, float32x4, int1,
    int16, int32, int32x2, int32x4, int64,
)
from aic.core.codegen.nvgpu.common.intrinsics import bf16x2_max_abs, ftz_max
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.packing import bf16_halves, packed_bf16, words
from aic.core.dialects import arith, llvm, nvvm, vector
from aic.core.dialects.arith import ICmp

HEADS = 64
HD = 512
COLS = 128
ROPE = 64
OFF_FREQS = HEADS * 16 * 16                  # the rope row of the item (after the [64 heads, 128 columns] bf16 tile)
SMEM_POSTMIX = OFF_FREQS + ROPE * 4 + 32


def _max_abs(b, x, y, ty):
    return bf16x2_max_abs(b, x, y)


def _block_scale(b, v):
    """Reduce four packed pairs per lane across the quad and encode UE8M0."""
    i32, f = b.i32, b.f32

    def mx(x, y):
        return packed_bf16(b, _max_abs, x, y)

    max_01 = mx(v[0], v[1])
    max_23 = mx(v[2], v[3])
    packed_max = mx(max_01, max_23)
    m3 = arith.andi(b, packed_max, 0x7FFF7FFF, int32)
    m3 = packed_bf16(b, arith.maxnumf, m3, i32(0))
    m3_halves = bf16_halves(b, m3)
    am = ftz_max(b, *m3_halves)
    for sh_ in (1, 2):
        am_peer = nvvm.shfl_sync(b, nvvm.ShflKind.BFLY, i32(-1), am, i32(sh_), i32(31), float32)
        am = ftz_max(b, am, am_peer)
    am = ftz_max(b, am, f("0x2EDBE6FF"))
    # 448 = 1.75 * 2**8. For BF16 peaks, carry the FP32 mantissa
    # into the exponent above 1.75. At exact ties below 448 the
    # reference fast division/log2 rounds upward (see threshold test).
    bits = arith.bitcast(b, am, float32, int32)
    below = arith.cmpi(b, ICmp.ULT, bits, 0x43e00000, int32)
    bias = arith.addi(b, bits, arith.select(b, below, i32(0x200000), i32(0x1fffff), int32), int32)
    e = arith.subi(b, arith.shrui(b, bias, 23, int32), 8, int32)
    inf = arith.cmpi(b, ICmp.EQ, bits, 0x7f800000, int32)
    e = arith.select(b, inf, i32(254), e, int32)
    inv = arith.bitcast(b, arith.shli(b, arith.subi(b, i32(254), e, int32), 23, int32), int32, float32)
    return e, inv


def postmix_stage(b, O, MIX, FR, POS, Q, SF, smem, *, plan, embedded=False):
    """The fused core reserves the first 24 blocks and pads using idle blocks."""
    problem = plan.problem
    T, G, GM = (problem.tokens, problem.groups, problem.group_major)
    hpg = HEADS // G
    d = hpg * HD
    kb_dim = d // 32
    i32 = b.i32
    f = b.f32
    sh = lambda offset: b.gep(smem, offset, int32, pointer_type=SHARED_PTR)
    thread_x = b.read_thread_x()
    block_x = b.read_block_x()
    lane = arith.andi(b, thread_x, 31, int32)
    wid = arith.shrui(b, thread_x, 5, int32)
    quad = arith.andi(b, lane, 3, int32)
    grp = arith.shrui(b, lane, 2, int32)
    # the two rows (heads) of the thread's fragment: their group and their column offset in the group's row

    def compute_head(half):
        wid_offset = arith.muli(b, wid, 16, int32)
        heads_base = arith.addi(b, wid_offset, grp, int32)
        return arith.addi(b, heads_base, 8 * half, int32)

    heads = [compute_head(half) for half in range(2)]
    hg = [arith.divui(b, h, hpg, int32) for h in heads]

    def compute_hcol(h, g):
        g_offset = arith.muli(b, g, hpg, int32)
        h_delta = arith.subi(b, h, g_offset, int32)
        return arith.muli(b, h_delta, HD, int32)

    hcol = [compute_hcol(h, g) for h, g in zip(heads, hg)]
    def mix_fragments():
        # A fragments: the mix rows of this warp
        wid_offset = arith.muli(b, wid, 16, int32)
        mixa_base = arith.addi(b, wid_offset, grp, int32)
        wid_i64 = arith.cast(b, mixa_base, int64)
        wid_offset_2 = arith.muli(b, wid_i64, HEADS * 2, int64)
        quad_i64 = arith.cast(b, quad, int64)
        quad_offset = arith.muli(b, quad_i64, 4, int64)
        mixa_base_2 = arith.addi(b, wid_offset_2, quad_offset, int64)
        mixa = b.gep(MIX, mixa_base_2)
        return [[b.ld(mixa, int32, offset=dr * HEADS * 2 + (s * 16 + dk) * 2, alignment=4) for dr, dk in ((0, 0), (8, 0), (0, 8), (8, 8))] for s in range(4)]

    # Fused and persistent blocks reuse their original preloaded weights.
    # Single-item blocks issue the dependent position load first.
    static_mix = mix_fragments() if not plan.single_item else None
    # ldmatrix addresses inside the tile: the row part and the 8 swizzled chunk offsets
    l7 = arith.andi(b, lane, 7, int32)
    l16 = arith.shrui(b, lane, 4, int32)
    lane_high = arith.shrui(b, lane, 3, int32)
    lane_masked = arith.andi(b, lane_high, 1, int32)
    lane_offset = arith.muli(b, lane_masked, 8, int32)
    ldbase_base = arith.addi(b, lane_offset, l7, int32)
    ldbase = arith.muli(b, ldbase_base, COLS * 2, int32)

    def compute_ldch(pp):
        l16_index = arith.addi(b, l16, 2 * pp, int32)
        l7_xor = arith.xori(b, l16_index, l7, int32)
        return arith.shli(b, l7_xor, 4, int32)

    ldch = [compute_ldch(pp) for pp in range(8)]
    if not embedded:
        nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)
        nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)
    # tile loads: chunk c = thread_id % 16 of rows 8 i + thread_id / 16, stored at the swizzled chunk c ^ ((thread_id / 16) % 8)
    c16 = arith.andi(b, thread_x, 15, int32)
    r8 = arith.shrui(b, thread_x, 4, int32)
    r8_offset = arith.muli(b, r8, 256, int32)
    r8_masked = arith.andi(b, r8, 7, int32)
    c16_xor = arith.xori(b, r8_masked, c16, int32)
    r8_scaled = arith.shli(b, c16_xor, 4, int32)
    ldaddr = arith.addi(b, r8_offset, r8_scaled, int32)
    r8_offset = arith.muli(b, r8, HD * 2, int32)
    c16_scaled = arith.shli(b, c16, 4, int32)
    gaddr_base = arith.addi(b, r8_offset, c16_scaled, int32)
    gaddr = arith.cast(b, gaddr_base, int64)
    low = i32(0xC3E0C3E0)              # bf16x2 (-448, -448)
    has_freqs = arith.cmpi(b, ICmp.ULT, thread_x, 16, int32)

    def item_body(item):
        t = arith.shrui(b, item, 2, int32)
        if plan.stagger:
            pair = arith.shrui(b, item, 3, int32)
            shifted = arith.addi(b, arith.addi(b, item, pair, int32), 1, int32)
            quarter = arith.andi(b, shifted, 3, int32)
        else:
            quarter = arith.xori(b, arith.andi(b, item, 3, int32), 3, int32)
        rope = arith.cmpi(b, ICmp.EQ, quarter, 3, int32)
        # the position of the rope quarter is loaded first and its rope row right after the tile loads are issued, so that both round trips overlap the tile's
        # (the library loads the rope row with the tile, the position one item ahead)
        t_i64 = arith.cast(b, t, int64)
        t_offset = arith.muli(b, t_i64, 8, int64)
        pos_at = b.gep(POS, t_offset)
        pos = b.ld_if(rope, pos_at, int64)
        A = static_mix if static_mix is not None else mix_fragments()
        t_offset = arith.muli(b, t_i64, HEADS * HD * 2, int64)
        quarter_i64 = arith.cast(b, quarter, int64)
        quarter_offset = arith.muli(b, quarter_i64, COLS * 2, int64)
        src_base = arith.addi(b, t_offset, quarter_offset, int64)
        o_ptr = b.gep(O, src_base)
        src = b.gep(o_ptr, gaddr)

        def compute_tile(i):
            src_ptr = b.gep(src, i * 8 * HD * 2)
            return b.ld(src_ptr, int32x4, alignment=16)

        tile = [compute_tile(i) for i in range(8)]
        pos_offset = arith.muli(b, pos, ROPE * 4, int64)
        fr_ptr = b.gep(FR, pos_offset)
        thread_id_i64 = arith.cast(b, thread_x, int64)
        thread_id_offset = arith.muli(b, thread_id_i64, 16, int64)
        fr = b.gep(fr_ptr, thread_id_offset)
        has_freqs_masked = arith.andi(b, has_freqs, rope, int1)
        freqs = b.ld_if(has_freqs_masked, fr, float32, count=4)
        for i, v in enumerate(tile):
            ldaddr_index = arith.addi(b, ldaddr, i * 2048, int32)
            ldaddr_ptr = sh(ldaddr_index)
            b.st(v, ldaddr_ptr, int32x4, alignment=16, pointer_type=SHARED_PTR)

        def emit_st():
            freqs_vec = vector.from_elements(b, freqs, float32x4)
            thread_id_scaled = arith.shli(b, thread_x, 4, int32)
            off_freqs_index = arith.addi(b, thread_id_scaled, OFF_FREQS, int32)
            thread_id_ptr = sh(off_freqs_index)
            return b.st(freqs_vec, thread_id_ptr, float32x4, alignment=16, pointer_type=SHARED_PTR)

        b.if_(arith.andi(b, has_freqs, rope, int1), emit_st)
        nvvm.barrier(b)

        def inverse_rope():            # in place: chunk c = 8 + thread_id % 8 of rows 16 i + thread_id / 8
            c8 = arith.andi(b, thread_x, 7, int32)
            r16 = arith.shrui(b, thread_x, 3, int32)
            r16_masked = arith.andi(b, r16, 7, int32)
            c8_plus_8 = arith.addi(b, c8, 8, int32)
            ca = arith.xori(b, r16_masked, c8_plus_8, int32)
            c8_scaled = arith.shli(b, c8, 5, int32)
            fs = arith.addi(b, c8_scaled, OFF_FREQS, int32)

            fl = []
            for k in range(2):
                fs_ptr = sh(arith.addi(b, fs, 16 * k, int32))
                values = b.ld(fs_ptr, float32x4, alignment=16, pointer_type=SHARED_PTR)
                fl.extend(vector.extract(b, values, [j], float32x4, float32) for j in range(4))
            mul = lambda x, y: nvvm.mulf(b, x, y, float32, rnd=nvvm.FPRoundingMode.RN, ftz=True)
            for i in range(4):
                r16_offset = arith.muli(b, r16, 256, int32)
                ca_scaled = arith.shli(b, ca, 4, int32)
                addr_base = arith.addi(b, r16_offset, ca_scaled, int32)
                addr_base_2 = arith.addi(b, addr_base, i * 16 * 256, int32)
                addr = sh(addr_base_2)
                addr_value = b.ld(addr, int32x4, alignment=16, pointer_type=SHARED_PTR)
                v = words(b, addr_value)
                for pr in range(4):
                    x0, x1 = bf16_halves(b, v[pr])
                    c = fl[2 * pr]
                    s = fl[2 * pr + 1]
                    x0_times_c = mul(x0, c)
                    x1_times_s = mul(x1, s)
                    o0 = nvvm.addf(b, x0_times_c, x1_times_s, float32, rnd=nvvm.FPRoundingMode.RN, ftz=True)
                    x1_times_c = mul(x1, c)
                    x0_times_s = mul(x0, s)
                    o1 = nvvm.subf(b, x1_times_c, x0_times_s, float32, rnd=nvvm.FPRoundingMode.RN, ftz=True)
                    o1_pair = nvvm.convert_f32x2_to_bf16x2(b, o1, o0, rnd=nvvm.FPRoundingMode.RN)
                    v[pr] = llvm.bitcast(b, o1_pair, bfloat16x2, int32)
                v_vec = vector.from_elements(b, v, int32x4)
                b.st(v_vec, addr, int32x4, alignment=16, pointer_type=SHARED_PTR)
            nvvm.barrier(b)
        b.if_(rope, inverse_rope)
        # output offsets of the two rows: the codes at Q + row * d + col + 8 quad, the scale byte in the SfAtom layout
        outo = []
        sfo = []
        for half in range(2):
            if GM:
                hg_offset = arith.muli(b, hg[half], T, int32)
                row = arith.addi(b, hg_offset, t, int32)
            else:
                t_offset = arith.muli(b, t, G, int32)
                row = arith.addi(b, t_offset, hg[half], int32)
            quarter_offset = arith.muli(b, quarter, COLS, int32)
            col = arith.addi(b, quarter_offset, hcol[half], int32)
            row_offset = arith.muli(b, row, d, int32)
            col_index = arith.addi(b, row_offset, col, int32)
            quad_scaled = arith.shli(b, quad, 3, int32)
            row_index = arith.addi(b, col_index, quad_scaled, int32)
            row_i64 = arith.cast(b, row_index, int64)
            outo.append(b.gep(Q, row_i64))
            col_high = arith.shrui(b, col, 5, int32)
            sfo.append(_sf_offset(b, row, col_high, kb_dim))
        sfw = [i32(0), i32(0)]
        # Keep the persistent Core register footprint. Standalone CTAs
        # interleave all sixteen MMA accumulators before quantization.
        span = 4
        for start in range(0, 4, span):
            acc = [[f(0.0)] * 4 for _ in range(4 * span)]
            for s in range(4):
                frags = []
                for pp in range(2 * span):
                    m_base = arith.addi(b, ldbase, ldch[start * 2 + pp], int32)
                    m_base_2 = arith.addi(b, m_base, s * 16 * COLS * 2, int32)
                    ldbase_ptr = sh(m_base_2)
                    m = nvvm.ldmatrix(b, ldbase_ptr, 4, nvvm.MMALayout.COL, (8, 8), nvvm.LdStMatrixEltType.B16, I32X4_STRUCT)
                    frags.append([llvm.extractvalue(b, m, [k], I32X4_STRUCT) for k in range(4)])
                for n in range(4 * span):
                    bb = frags[n // 2][2 * (n % 2):2 * (n % 2) + 2]
                    r = nvvm.mma_sync(b, A[s], bb, acc[n], int32, int32, float32, F32X4_STRUCT, (16, 8, 16), nvvm.MMALayout.ROW,
                                      nvvm.MMALayout.COL, a_ptx_type=nvvm.MMATypes.BF16, b_ptx_type=nvvm.MMATypes.BF16)
                    acc[n] = [llvm.extractvalue(b, r, [k], F32X4_STRUCT) for k in range(4)]
            for gh in range(span):
                gq = start + gh
                codes = [[None, None], [None, None]]
                for half in range(2):

                    def compute_v(x):
                        acc_pair = nvvm.convert_f32x2_to_bf16x2(b, acc[gh * 4 + x][2 * half + 1], acc[gh * 4 + x][2 * half],
                                                                rnd=nvvm.FPRoundingMode.RN)
                        return llvm.bitcast(b, acc_pair, bfloat16x2, int32)

                    v = [compute_v(x) for x in range(4)]
                    e, inv = _block_scale(b, v)
                    e_shifted = arith.shli(b, e, 8 * gq, int32)
                    sfw[half] = arith.ori(b, sfw[half], e_shifted, int32)
                    scale = nvvm.convert_f32x2_to_bf16x2(b, inv, inv, rnd=nvvm.FPRoundingMode.RN)
                    for x in range(0, 4, 2):
                        parts = []
                        for vv in (v[x], v[x + 1]):
                            pair = llvm.bitcast(b, vv, int32, bfloat16x2)
                            pr = arith.mulf(b, pair, scale, bfloat16x2)
                            pr_bits = llvm.bitcast(b, low, int32, bfloat16x2)
                            pr = arith.maxnumf(b, pr, pr_bits, bfloat16x2)
                            code_i32 = llvm.bitcast(b, pr, bfloat16x2, int32)
                            lo, hi = bf16_halves(b, code_i32)
                            code = nvvm.convert_f32x2_to_f8x2(b, hi, lo, rnd=nvvm.FPRoundingMode.RN,
                                                             sat=nvvm.SaturationMode.SATFINITE)
                            parts.append(arith.cast(b, code, int32, src=int16))
                        parts_shifted = arith.shli(b, parts[1], 16, int32)
                        codes[half][x // 2] = arith.ori(b, parts[0], parts_shifted, int32)
                wv = [nvvm.prmt(b,
                                nvvm.PermuteMode.DEFAULT, i32(sel), codes[0][k], hi=codes[1][k]) for k in range(2) for sel in (0x5410, 0x7632)]
                tw = _quad_transpose(b, lane, wv)
                for half, sel in ((0, 0x5410), (1, 0x7632)):
                    pair = [nvvm.prmt(b, nvvm.PermuteMode.DEFAULT, i32(sel), tw[k], hi=tw[k + 1]) for k in (0, 2)]
                    pair_vec = vector.from_elements(b, pair, int32x2)
                    b.st(pair_vec, outo[half], int32x2, offset=gq * 32, alignment=8)
        writer = arith.cmpi(b, ICmp.EQ, quad, 0, int32)
        for half in range(2):
            sfo_i64 = arith.cast(b, sfo[half], int64)
            sf_ptr = b.gep(SF, sfo_i64)
            b.st_if(writer, sfw[half], sf_ptr, int32)
        if not plan.single_item:
            nvvm.barrier(b)
            return (arith.addi(b, item, plan.grid, int32),)

    if plan.padding_blocks:
        b.if_(arith.cmpi(b, ICmp.ULT, block_x, T * 4, int32), lambda: item_body(block_x))
    elif plan.single_item:
        item_body(block_x)
    else:
        b.while_(lambda item: (arith.cmpi(b, ICmp.ULT, item, T * 4, int32), item),
                 item_body, [(block_x, int32)], [int32])
    # zero the padding rows of the scale tensor
    rows = G * T
    wpr = kb_dim // 4
    pad_words = ((rows + 127) // 128 * 128 - rows) * wpr
    if pad_words:
        def pad(i):
            r = arith.divui(b, i, wpr, int32)
            r_offset = arith.muli(b, r, wpr, int32)
            i_delta = arith.subi(b, i, r_offset, int32)
            kb = arith.shli(b, i_delta, 2, int32)
            zero_const = i32(0)
            r_index = arith.addi(b, r, rows, int32)
            scale_offset = _sf_offset(b, r_index, kb, kb_dim)
            u_i64 = arith.cast(b, scale_offset, int64)
            sf_ptr = b.gep(SF, u_i64)
            b.st(zero_const, sf_ptr, int32, alignment=4)
            if not plan.padding_blocks:
                return (arith.addi(b, i, plan.grid * 128, int32),)
        if not plan.padding_blocks:
            first = arith.addi(b, arith.muli(b, block_x, 128, int32), thread_x, int32)
            b.while_(lambda i: (arith.cmpi(b, ICmp.ULT, i, pad_words, int32), i),
                     pad, [(first, int32)], [int32])
            return
        # Only blocks beyond the compute grid clear padding.
        pad_block = arith.subi(b, block_x, T * 4, int32)
        word = arith.addi(b, arith.muli(b, pad_block, 128, int32), thread_x, int32)
        b.if_(arith.cmpi(b, ICmp.ULT, word, pad_words, int32), lambda: pad(word))


def _sf_offset(b, row, kb, kb_dim):
    """the byte of (row, 32 column block kb) in the SfAtom layout: ((row / 128) * (kb_dim / 4) + kb / 4) * 512 + (row % 32) * 16 + ((row % 128) / 32) * 4 + kb % 4"""
    row_high = arith.shrui(b, row, 7, int32)
    row_offset = arith.muli(b, row_high, kb_dim // 4, int32)
    kb_high = arith.shrui(b, kb, 2, int32)
    atom_base = arith.addi(b, row_offset, kb_high, int32)
    atom = arith.shli(b, atom_base, 9, int32)
    row_masked = arith.andi(b, row, 31, int32)
    row_scaled = arith.shli(b, row_masked, 4, int32)
    atom_index = arith.addi(b, atom, row_scaled, int32)
    row_high = arith.shrui(b, row, 5, int32)
    row_masked_2 = arith.andi(b, row_high, 3, int32)
    row_scaled_2 = arith.shli(b, row_masked_2, 2, int32)
    atom_index_2 = arith.addi(b, atom_index, row_scaled_2, int32)
    kb_masked = arith.andi(b, kb, 3, int32)
    return arith.addi(b, atom_index_2, kb_masked, int32)


def _quad_transpose(b, lane, wv):
    """the 4 x 4 transpose of the words wv over the 4 lanes of a quad (word k of lane j -> word j of lane k): two butterflies (lanes ^ 2, then ^ 1)"""
    i32 = b.i32
    lane_masked = arith.andi(b, lane, 2, int32)
    hi = arith.cmpi(b, ICmp.NE, lane_masked, 0, int32)
    lane_masked = arith.andi(b, lane, 1, int32)
    odd = arith.cmpi(b, ICmp.NE, lane_masked, 0, int32)
    sel = lambda c, x, y: arith.select(b, c, x, y, int32)
    bfly = lambda v, s: nvvm.shfl_sync(b, nvvm.ShflKind.BFLY, i32(-1), v, i32(s), i32(31), int32)
    hi_selected = sel(hi, wv[0], wv[2])
    hi_selected_bfly = bfly(hi_selected, 2)
    hi_selected_2 = sel(hi, wv[1], wv[3])
    a0 = hi_selected_bfly
    a1 = bfly(hi_selected_2, 2)
    x = [sel(hi, a0, wv[0]), sel(hi, a1, wv[1]), sel(hi, wv[2], a0), sel(hi, wv[3], a1)]
    odd_selected = sel(odd, x[0], x[1])
    odd_selected_bfly = bfly(odd_selected, 1)
    odd_selected_2 = sel(odd, x[2], x[3])
    b0 = odd_selected_bfly
    b1 = bfly(odd_selected_2, 1)
    return [sel(odd, b0, x[0]), sel(odd, x[1], b0), sel(odd, b1, x[2]), sel(odd, x[3], b1)]


def gen_postmix_kernel(plan, name="hca_postmix"):
    b = KernelBuilder([GLOBAL_PTR] * 6)
    postmix_stage(b, *b.args, b.smem_ptr(SMEM_POSTMIX), plan=plan)
    return name, b.func(name, max_threads=128)
