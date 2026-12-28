"""postmix_quant kernel (aic/importer/quant.py): EB5's cross-head postmix folded into the wo_a FP8 quantization.

    y[t, h, :] = bf16( sum_h' mix[h, h'] * x[t, h', :] )              x [T, nh, 512] bf16 (the [T, G, D] view of the caller), mix [nh, nh] bf16
    q, packed UE8M0 scales = group quantization (groups of 128 columns) of y, as group_quant_ue8m0

Each CTA handles one token or one 128-column group within a token. The
input is staged with cp.async through padded shared memory. Each
warp owns the 16 heads (rows) of one m tile and runs the contraction on the tensor cores (`mma.sync.m16n8k16` bf16, float32 accumulation) with the
B fragments read by `ldmatrix.trans` (no bank conflicts: rows padded by 16 bytes) and the A fragments (mix) held in registers. The accumulators
(rows g and g + 8, columns 8 j + 2 t, 2 t + 1 of the quarter) are rounded to bf16, the row maximum over the 128 columns is reduced over the four lanes
of a row (xor shuffles) and gives the UE8M0 exponent. Split CTAs store one scale byte per head and use direct pair stores only for head tiles.
The full-token path stages codes for vector stores and packs all four exponents into one scale word.
"""

from dataclasses import dataclass

from aic.core.errors import PolyUnsupported
from aic.core.codegen.dtypes import (
    F32X4_STRUCT, WORKGROUP, bfloat16, bfloat16x2, float32, float32x2, index, int16,
    int32, int32x4, int8, memref_type, smem_type, vector as vector_type,
)
from aic.core.codegen.layout import strides
from aic.core.codegen.nvgpu.common.constraints import require_flags, require_integers
from aic.core.codegen.nvgpu.common.intrinsics import bf16x2
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.packing import bf16_halves
from aic.core.dialects import arith, gpu, llvm, memref, nvgpu, nvvm, vector
from aic.core.dialects.arith import ICmp

from aic.problems.postmix import PostmixProblem
from aic.core.codegen.nvgpu.common.ue8m0 import encode_pairs, exponent, group_max
from aic.core.rope import rotate_components
from aic.problems.group_quant import scale_strides
from aic.sched.nvgpu.target import B200, NvidiaTarget, resolve_chip
from aic.sched.nvgpu.sm100.postmix import PostmixSchedule, postmix_schedule

_QUARTER = 128
_HD = 512


@dataclass(frozen=True)
class PostmixPlan:
    problem: PostmixProblem
    schedule: PostmixSchedule
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    input_pitch: int
    output_pitch: int
    input_bytes: int
    smem: int


def lower_postmix(problem, schedule, arrays, *, chip="sm_100a"):
    if not NvidiaTarget(chip).is_sm100:
        raise PolyUnsupported("postmix requires SM100")
    x, mix, q, s = arrays[:4]
    T, G, D, nh = problem.tokens, problem.groups, problem.columns, problem.heads
    parts = schedule.column_tiles
    require_integers(T, G, D, nh, problem.head_dim, parts, schedule.stages, schedule.min_blocks, schedule.head_tiles)
    require_flags(schedule.direct_store, schedule.pdl)
    if (min(T, G, D, nh) <= 0 or nh > 64 or nh % 16 or nh % G or D % 512
            or problem.head_dim != _HD or T > 2147483647):
        raise PolyUnsupported("invalid postmix shape")
    if parts not in (1, 4) or not 1 <= schedule.stages <= 4 // parts:
        raise PolyUnsupported("invalid postmix column schedule")
    if problem.position_type is not None:
        frequencies, positions = arrays[4:]
        if frequencies.align < 8 or strides(frequencies) != [64, 1] or strides(positions) != [1]:
            raise PolyUnsupported("inverse RoPE needs aligned dense frequencies and contiguous positions")
    pitch = scale_strides(T)[1]
    if getattr(s, "is_arg", False) and (strides(s) != [1, D // 512 * pitch, pitch] or s.align < 4):
        raise PolyUnsupported("postmix requires padded column-major scale words")
    xs = strides(x)
    qs = strides(q)
    ms = strides(mix)
    if (xs != [G * D, D, 1] or qs != [G * D, D, 1] or ms != [nh, 1] or min(a.align for a in (x, mix, q)) < 16):
        raise PolyUnsupported("postmix_quant needs contiguous x, mix and q with 16-byte aligned bases")
    px, po = _QUARTER + 8, _QUARTER // 2 + 8
    x_bytes = schedule.stages * nh * px * 2
    smem = x_bytes if schedule.direct_store else x_bytes + nh * po * 2
    if schedule.min_blocks < 1 or smem * schedule.min_blocks > B200.shared_per_sm:
        raise PolyUnsupported("invalid postmix shared memory budget")
    if parts == 1 and schedule.direct_store:
        raise PolyUnsupported("direct stores require partitioning")
    tiles = schedule.head_tiles
    if tiles != 1 and (not schedule.direct_store or tiles != 2 or parts != 4 or nh != 64):
        raise PolyUnsupported("head partitioning requires four independent quarters and 64 heads")
    return PostmixPlan(problem, schedule, (T, parts, tiles), (32 * (nh // 16) // tiles, 1, 1),
                       px, po, x_bytes, smem)


def gen_postmix_quant(prog, m, idx=0, *, chip=None):
    problem, arrays = m.problem, m.arrays
    plan = lower_postmix(problem, postmix_schedule(problem), arrays, chip=resolve_chip(chip))
    return emit_postmix(prog, arrays, idx, plan)


def emit_postmix(prog, arrays, idx, plan):
    from aic.core.codegen.nvgpu.spec import KernelSpec, kernel_symbol

    x, mix, q, s = arrays[:4]
    problem = plan.problem
    T, G, D, nh = problem.tokens, problem.groups, problem.columns, problem.heads
    split = plan.schedule.column_tiles > 1
    direct = plan.schedule.direct_store
    hpg = nh // G
    MT = KS = nh // 16
    NQ = 4 // plan.schedule.column_tiles
    NS = plan.schedule.stages
    PX, PO = plan.input_pitch, plan.output_pitch
    x_bytes, NT = plan.input_bytes, plan.block[0]
    xty, mty = x.mr(), mix.mr()
    # Independent CTAs own disjoint bytes in each little-endian UE8M0 word.
    sty = (memref_type((*s.shape, 4), int8, strides=(*(4 * v for v in strides(s)), 1))
           if split else s.mr())
    qty = memref_type((T, G, D // 2), int16) if direct else memref_type((T, G, D), int8)
    rope = problem.position_type is not None
    b = KernelBuilder([xty, mty, qty, sty, *(a.mr() for a in arrays[4:])])
    m_x, m_mix, m_q, m_s, *rotation = zip(b.args, b.arg_types, strict=True)
    c = b.index
    ci = b.i32
    cf = b.f32

    def cvt_pair(lo, hi):
        return bf16x2(b, hi, lo)

    word_type = vector_type(1, int32)

    def word(v, vty):
        word_bits = vector.bitcast(b, v, vty, word_type)
        return vector.extract(b, word_bits, [0], word_type, int32)

    dyn_ty = smem_type("?")
    xs_ty = memref_type((NS * nh, PX), bfloat16, WORKGROUP)
    os_ty = memref_type((MT * 16, PO), int16, WORKGROUP)
    o32_ty = memref_type((MT * 16, PO // 2), int32, WORKGROUP)
    smem = (gpu.dynamic_shared_memory(b, dyn_ty), dyn_ty)
    Xs = (memref.view(b, smem, c(0), [], xs_ty), xs_ty)
    if not direct:
        Os = (memref.view(b, smem, c(x_bytes), [], os_ty), os_ty)
        Os32 = (memref.view(b, smem, c(x_bytes), [], o32_ty), o32_ty)
    if plan.schedule.pdl:
        nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)
    block_x = b.block_x_index()
    quarter = b.block_y_index() if split else None
    column_base = arith.muli(b, quarter, _QUARTER, index) if split else None
    thread_x = b.thread_x_index()
    lane = arith.remui(b, thread_x, 32, index)
    if rope:
        frequencies, positions = rotation
        pos = arith.index_cast(b, memref.load(b, positions, [block_x]), problem.position_type, index)
        wrapped = arith.addi(b, pos, arrays[4].shape[0], index)
        pos = arith.select(b, arith.cmpi(b, ICmp.SLT, pos, 0, index), wrapped, pos, index)
        pair = vector.load(b, frequencies, [pos, arith.muli(b, lane, 2, index)], float32x2, alignment=8)
        cosine = vector.extract(b, pair, [0], float32x2, float32)
        sine = vector.extract(b, pair, [1], float32x2, float32)
        words = memref_type((NS * nh, PX // 2), int32, WORKGROUP)
        packed_input = (memref.view(b, smem, c(0), [], words), words)
    mt = arith.divui(b, thread_x, 32, index)
    if plan.grid[2] > 1:
        mt = arith.addi(b, mt, arith.muli(b, b.block_z_index(), NT // 32, index), index)
    g = arith.divui(b, lane, 4, index)
    t = arith.remui(b, lane, 4, index)

    # ---- cp.async of the token's tile: group q = columns 128 q .. 128 q + 127 of all heads into slot q % NS; every thread copies nh * 16 / NT chunks of 16 bytes
    per = nh * (_QUARTER // 8) // NT
    groups = {}

    def issue(qq):
        toks = []
        for i in range(per):
            idx_ = arith.addi(b, thread_x, NT * i, index)
            row = arith.divui(b, idx_, _QUARTER // 8, index)
            idx_local = arith.remui(b, idx_, _QUARTER // 8, index)
            lc = arith.muli(b, idx_local, 8, index)
            rh = arith.divui(b, row, hpg, index)
            rl = arith.remui(b, row, hpg, index)
            rl_offset = arith.muli(b, rl, _HD, index)
            gc_base = arith.addi(b, rl_offset, lc, index)
            gc = arith.addi(b, gc_base, column_base if split else qq * _QUARTER, index)
            row_index = arith.addi(b, row, qq % NS * nh, index)
            toks.append(nvgpu.device_async_copy(b, m_x[0], [block_x, rh, gc], Xs[0], [row_index, lc], 8, xty, xs_ty, bypass_l1=True))
        groups[qq] = nvgpu.device_async_create_group(b, toks)

    for qq in range(NS):
        issue(qq)
    # ---- the A operand (mix rows of this warp's m tile), kept in registers: per k step a0 (row g, k 2t), a1 (row g + 8), a2 (row g, k 2t + 8), a3
    mt_offset = arith.muli(b, mt, 16, index)
    row0 = arith.addi(b, mt_offset, g, index)
    row1 = arith.addi(b, row0, 8, index)
    afr = []
    for ks in range(KS):
        t_offset = arith.muli(b, t, 2, index)
        k0 = arith.addi(b, t_offset, 16 * ks, index)
        k1 = arith.addi(b, k0, 8, index)
        afr.append([word(vector.load(b, m_mix, [r_, k_], bfloat16x2, alignment=4), bfloat16x2) for k_ in (k0, k1) for r_ in (row0, row1)])
    zero = cf(0.0)
    rows = [row0, row1]
    hg = [arith.divui(b, r_, hpg, index) for r_ in rows]
    hi = [arith.remui(b, r_, hpg, index) for r_ in rows]
    # ldmatrix row addresses of this lane: matrix lane / 8 = (k half (lane / 8) % 2, column half lane / 16), row lane % 8
    lm = arith.divui(b, lane, 8, index)
    lm_mod_2 = arith.remui(b, lm, 2, index)
    lm_offset = arith.muli(b, lm_mod_2, 8, index)
    lane_mod_8 = arith.remui(b, lane, 8, index)
    l_k = arith.addi(b, lm_offset, lane_mod_8, index)
    lm_div_2 = arith.divui(b, lm, 2, index)
    l_c = arith.muli(b, lm_div_2, 8, index)
    pk = [ci(0), ci(0)]
    orow = rows
    for qq in range(NQ):
        nvgpu.device_async_wait(b, groups[qq], num_groups=len(groups) - 1 - qq)
        gpu.barrier(b)
        if rope and qq == NQ - 1:
            # inverse RoPE of the last 64 columns of every head, in place in shared memory: (xr, xi) * (c - i s), the library's contraction
            # re = fma(xr, c, xi * s), im = fma(xi, c, -(xr * s)), rounded to bf16
            def rotate_tail():
                slot = (qq % NS) * nh
                for i in range(nh * 32 // NT):
                    idx_ = arith.addi(b, thread_x, NT * i, index)
                    idx_div_32 = arith.divui(b, idx_, 32, index)
                    hrow = arith.addi(b, idx_div_32, slot, index)
                    pr_ = arith.remui(b, idx_, 32, index)
                    wcol = arith.addi(b, (_QUARTER - 64) // 2, pr_, index)
                    wd = memref.load(b, packed_input, [hrow, wcol])
                    xr, xi = bf16_halves(b, wd)
                    re, im = rotate_components(b, xr, xi, cosine, sine, inverse=True)
                    memref.store(b, cvt_pair(re, im), packed_input, [hrow, wcol])
                gpu.barrier(b)
            if split:
                b.if_(arith.cmpi(b, ICmp.EQ, quarter, 3, index), rotate_tail)
            else:
                rotate_tail()
        pk_y = [[None] * 16 for _ in range(2)]                              # [row][tile] y = bf16(acc) as a packed pair (columns 8 j + 2 t, 2 t + 1)
        for half in range(2):                                               # 8 n tiles at a time: 32 accumulators live instead of 64
            acc = [[zero] * 4 for _ in range(8)]
            for ks in range(KS):
                for tp in range(4 * half, 4 * half + 4):
                    kr = arith.addi(b, l_k, 16 * ks + (qq % NS) * nh, index)
                    cc = arith.addi(b, l_c, 16 * tp, index)
                    v = nvgpu.ldmatrix(b, Xs[0], [kr, cc], xs_ty, vector_type((4, 2), bfloat16), 4, transpose=True)
                    regs = [word(vector.extract(b, v, [e], vector_type((4, 2), bfloat16), bfloat16x2), bfloat16x2) for e in range(4)]
                    for h2 in range(2):
                        tl_ = 2 * (tp - 4 * half) + h2
                        r = nvvm.mma_sync(b, afr[ks], regs[2 * h2:2 * h2 + 2], acc[tl_], int32, int32, float32, F32X4_STRUCT,
                                          (16, 8, 16), nvvm.MMALayout.ROW, nvvm.MMALayout.COL, a_ptx_type=nvvm.MMATypes.BF16, b_ptx_type=nvvm.MMATypes.BF16)
                        acc[tl_] = [llvm.extractvalue(b, r, [j], F32X4_STRUCT) for j in range(4)]
            for tl_ in range(8):
                for rr in range(2):
                    pk_y[rr][8 * half + tl_] = cvt_pair(acc[tl_][2 * rr], acc[tl_][2 * rr + 1])
        if qq + NS < NQ:             # every warp is done with the slot: refill it with the quarter NS ahead
            gpu.barrier(b)
            issue(qq + NS)
        # ---- epilogue of the quarter, in the packed bf16 domain: y = bf16(acc) as bf16x2 pairs (columns 8 j + 2 t, 2 t + 1), abs / max / the 2^k multiplier
        # and the clamp on pairs (2^k and 448 are exact in bf16, so the results are those of the float32 multiply and minimum), then widened for the fp8 conversion
        for rr in range(2):
            mx = group_max(b, pk_y[rr], (1, 2), packed_abs=True)
            exp = exponent(b, mx)
            for tile, pw in enumerate(encode_pairs(b, pk_y[rr], exp)):
                t_index = arith.addi(b, 4 * tile, t, index)
                if direct:
                    head_base = arith.muli(b, hi[rr], _HD // 2, index)
                    offset = arith.muli(b, quarter, _QUARTER // 2, index)
                    base = arith.addi(b, head_base, offset, index)
                    col = arith.addi(b, base, t_index, index)
                    memref.store(b, pw, m_q, [block_x, hg[rr], col])
                else:
                    memref.store(b, pw, Os, [orow[rr], t_index])
            exp_masked = arith.andi(b, exp, 255, int32)
            sb = arith.shli(b, exp_masked, 8 * qq, int32)
            pk[rr] = arith.ori(b, pk[rr], sb, int32)
        if direct:
            continue
        # Each warp reads only the 16 rows it wrote.
        nvvm.bar_warp_sync(b, ci(-1))
        for i in range(4):                                                  # 16 rows x 8 chunks of 16 bytes of this warp, 4 per lane
            vi = arith.addi(b, lane, 32 * i, index)
            rl = arith.divui(b, vi, 8, index)
            ch = arith.remui(b, vi, 8, index)
            mt_offset = arith.muli(b, mt, 16, index)
            srow = arith.addi(b, mt_offset, rl, index)

            def compute_wd(k4):
                ch_offset = arith.muli(b, ch, 4, index)
                wds_base = arith.addi(b, ch_offset, k4, index)
                return memref.load(b, Os32, [srow, wds_base])

            wds = [compute_wd(k4) for k4 in range(4)]
            wds_vec = vector.from_elements(b, wds, int32x4)
            bcv = vector.bitcast(b, wds_vec, int32x4, vector_type(16, int8))
            hgv = arith.divui(b, srow, hpg, index)
            hiv = arith.remui(b, srow, hpg, index)
            hiv_offset = arith.muli(b, hiv, _HD, index)
            ch_offset = arith.muli(b, ch, 16, index)
            ch_index = arith.addi(b, ch_offset, qq * _QUARTER, index)
            if split:
                ch_index = arith.addi(b, ch_index, column_base, index)
            gcol = arith.addi(b, hiv_offset, ch_index, index)
            vector.store(b, bcv, m_q, [block_x, hgv, gcol], vector_type(16, int8), alignment=16)
    # ---- the scale words: lane t = 0 of every row group stores the word of its head
    def scales():
        for rr in range(2):
            pos = [block_x, hg[rr], hi[rr]]
            if split:
                memref.store(b, arith.trunci(b, pk[rr], int32, int8), m_s, [*pos, quarter])
            else:
                memref.store(b, pk[rr], m_s, pos)
    b.if_(arith.cmpi(b, ICmp.EQ, t, 0, index), scales)
    if plan.schedule.pdl:
        nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)
    name = kernel_symbol(idx) + ("_postmix_rope_quant" if rope else "_postmix_quant")
    text = b.func(name, max_threads=NT, min_blocks=plan.schedule.min_blocks)
    spec = KernelSpec(name, text, list(arrays), plan.grid, plan.block, prog.stmts[0], plan.smem)
    spec.pdl = plan.schedule.pdl
    return spec
