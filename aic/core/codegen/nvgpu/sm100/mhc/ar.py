"""fused_all_reduce_mhc as an aic-generated kernel, a bit-exact replica of halops `fused_all_reduce_mhc` for hc = 4, hidden = 4096.

One cluster of 16 CTAs per token, 256 threads per CTA, thread h = rank * 256 + thread_id owns column h of every stream. Built in steps, each checked against
halops bit for bit (tests/ops/test_mhc_step*.py, tests/ops/test_mhc_ar.py):
  2a  post-mix          residual_out[j] = bf16(post[j] * x + sum_i comb[i, j] * residual[i]), the f32x2 chain of halops `post_residual_and_reduce`
  2b  mix dot products and Gram partials, warp ReduceScatter, 16 CTA cluster exchange, token scalars (post_out, comb logits)
  2c  + RMSNorm and MXFP8 quantization of the layer input
  2d  + Sinkhorn of the comb logits in a 9th warp; step 4 fuses the all-reduce of x (the Lamport protocol of halops `kFuseAR`)
The instruction choices come from the PTX of the halops kernel (ANALYSIS.md, "指令规格"): the kernels are built with f32 denormals flushed (every f32
op is `.ftz`), the post-mix is `fma.rn.ftz.f32x2`. The target backend compiles the emitted MLIR to PTX."""

import struct
from dataclasses import dataclass

from aic.core.codegen.dtypes import (
    CLUSTER_PTR, GLOBAL_PTR, SHARED_PTR, WORKGROUP, bfloat16, float32, float32x2, float32x4, int1,
    int16, int32, int32x4, int64, int8, memref_type,
)
from aic.core.codegen.nvgpu.common.intrinsics import bf16x2, fma_f32x2, ftz_max, ftz_min, rcp_rn_ftz, saturate_ftz
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.packing import bf16_halves, words
from aic.core.dialects import arith, llvm, math, memref, nvvm, vector
from aic.core.dialects.arith import ICmp
from aic.core.ir.builder import Value
from aic.problems.mhc.ar import HC, HIDDEN, MIX
from aic.sched.nvgpu.sm100.mhc.ar import CLUSTER, COLS

from ..communication.multicast import sanitize

GRAM = HC * (HC + 1) // 2              # 10
PARTIALS = MIX + GRAM                  # 34
PAD = (PARTIALS + 3) // 4 * 4          # 36
WARPS = COLS // 32                     # 8
RS_LEVELS = [(34, 16, 17), (17, 8, 9), (9, 4, 5), (5, 2, 3), (3, 1, 2)]    # (kN, mask, kHalf) of halops ReduceScatter<34, 16>, outermost first
# shared memory layout (bytes)
SM_RED = 0                             # [WARPS][PAD] f32
SM_CL = SM_RED + WARPS * PAD * 4       # [CLUSTER][PAD] f32
SM_TOT = SM_CL + CLUSTER * PAD * 4     # [PARTIALS] f32
SM_HCS = SM_TOT + 40 * 4               # [3] f32 (padded)
SM_HCB = SM_HCS + 4 * 4                # [MIX] f32
SM_BAR = SM_HCB + 32 * 4               # mbarrier of the cluster exchange, 8 bytes
SM_TOTBAR = SM_BAR + 8                 # mbarrier: totals final (9th warp)
SM_PC = SM_BAR + 16                    # [16] f32: the comb after Sinkhorn (comb_is_logits)
SM_XS = SM_PC + 16 * 4                 # [256] bf16: this CTA's slice of the all-reduced x
SM_TOTAL = SM_XS + COLS * 2

SMEM = memref_type(SM_TOTAL, int8, WORKGROUP)


def f32_bits(x):
    return struct.unpack(">I", struct.pack(">f", x))[0]


@dataclass(frozen=True)
class _Buffers:
    layer: Value
    residual: Value
    post: Value
    comb: Value
    fn: Value | None = None
    hc_scale: Value | None = None
    hc_base: Value | None = None
    residual_out: Value | None = None
    post_out: Value | None = None
    mix_out: Value | None = None
    norm_weight: Value | None = None
    layer_out: Value | None = None
    q_out: Value | None = None
    sf_out: Value | None = None
    counters: Value | None = None


@dataclass(frozen=True)
class _Scalars:
    rms_eps: Value
    pre_eps: Value
    post_mult: Value
    norm_eps: Value
    sk_eps: Value | None = None
    repeat: Value | None = None


@dataclass(frozen=True)
class _Exchange:
    slot_bytes: Value
    tp_rank: Value
    num_counters: Value
    own: Value
    peers: tuple[Value, ...]


@dataclass(frozen=True)
class _Token:
    rms: Value
    sigmoid: Value
    pre: list[Value]
    rn_arg: Value
    q: Value
    j: Value
    is_post: Value


class _Builder(KernelBuilder):
    """KernelBuilder with the value sequences of this kernel: i32 arithmetic with immediates, element addresses, the static shared memory, bf16 and
    f32x2 values."""

    def elem(self, base, index, size):
        """global base + index (i32, unsigned) * size bytes"""
        index_i64 = arith.cast(self, index, int64)
        byte_offset = arith.muli(self, index_i64, self.i64(size), int64)
        return self.gep(base, byte_offset)

    def bind_smem(self):
        """the static shared memory of the kernel (the workgroup attribution) as an !llvm.ptr<3>"""
        base = memref.extract_aligned_pointer_as_index(self, (self.workgroup[0], SMEM))
        base_i64 = arith.cast(self, base, int64)
        self.sm = llvm.inttoptr(self, base_i64, int64, SHARED_PTR)

    def sh(self, offset, index=None, scale=4):
        """the shared memory address offset + index (i32) * scale bytes"""
        p = self.sm
        if index is not None:
            if scale != 1:
                p_choice = arith.muli(self, index, scale, int32)
            else:
                p_choice = index
            p = self.gep(p, p_choice, int32, SHARED_PTR)
        return self.gep(p, offset, pointer_type=SHARED_PTR) if offset else p

    def lds(self, offset, index=None, scale=4, ty=float32, alignment=4):
        offset_ptr = self.sh(offset, index, scale)
        return self.ld(offset_ptr, ty, alignment=alignment, pointer_type=SHARED_PTR)

    def sts(self, value, offset, index=None, scale=4, ty=float32, alignment=4):
        offset_ptr = self.sh(offset, index, scale)
        self.st(value, offset_ptr, ty, alignment=alignment, pointer_type=SHARED_PTR)

    def from_bf16(self, h16):
        """the f32 of a bf16 bit pattern (i16): a shift"""
        h16_i32 = arith.cast(self, h16, int32, src=int16)
        h16_shifted = arith.shli(self, h16_i32, 16, int32)
        return arith.bitcast(self, h16_shifted, int32, float32)

    def to_bf16(self, x):
        """cvt.rn.bf16.f32 as an i16 bit pattern"""
        x_bf16 = arith.truncf(self, x, float32, bfloat16)
        return arith.bitcast(self, x_bf16, bfloat16, int16)

    def ld_bf16(self, base, index):
        base_ptr = self.elem(base, index, 2)
        base_value = self.ld(base_ptr, int16, alignment=2)
        return self.from_bf16(base_value)

    def ld_f32(self, base, index):
        base_ptr = self.elem(base, index, 4)
        return self.ld(base_ptr, float32, alignment=4)

    def pair(self, lo, hi):
        return vector.from_elements(self, [lo, hi], float32x2)

    def splat(self, x):
        return self.pair(x, x)

    def unpair(self, v):
        return tuple(vector.extract(self, v, [k], float32x2, float32) for k in range(2))

    def mul2(self, a, b):
        return arith.mulf(self, a, b, float32x2)

    def add2(self, a, b):
        return arith.addf(self, a, b, float32x2)

    def fma(self, a, b, c, rnd=nvvm.FPRoundingMode.RN):
        return nvvm.fma(self, a, b, c, rnd, float32, ftz=True)

    def shfl(self, kind, x, lane):
        return nvvm.shfl_sync(self, kind, self.i32(-1), x, self.i32(lane), self.i32(31), float32)

    def bar(self, barrier_id, threads):
        nvvm.barrier(self, barrier_id=self.i32(barrier_id), number_of_threads=self.i32(threads))

    def wait_cluster_parity0(self, barrier):
        """mbarrier.try_wait.parity.acquire.cluster of phase 0 in a loop"""

        def pending():
            barrier_mbarrier_try_wait = nvvm.mbarrier_try_wait(self, barrier, self.i32(0), state_type=int32, scope=nvvm.MemScopeKind.CLUSTER)
            return (arith.xori(self, barrier_mbarrier_try_wait, self.const(1, int1), int1),)

        self.while_(pending, lambda: ())

    def when(self, condition, body):
        """scf.if without results; body's return value is dropped"""
        def then():
            body()
        self.if_(condition, then)

    def pdl_wait(self):
        nvvm.griddepcontrol(self, nvvm.GridDepActionKind.WAIT)

    def pdl_launch(self):
        nvvm.griddepcontrol(self, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)


def post_mix(b, g, tok, h, thread_id, comb_smem=False, x_smem=False):
    """Step 2a. Loads x, residual, post, comb of (tok, column h), stores residual_out, returns the rounded streams as f32 values rf[0..3].
    comb_smem: the comb comes from shared memory (SM_PC); x_smem: x is the all-reduced slice in shared memory (SM_XS)."""
    if not x_smem:
        tok_offset = arith.muli(b, tok, HIDDEN, int32)
        xh_base = arith.addi(b, tok_offset, h, int32)
        xh = b.ld_bf16(g.layer, xh_base)
    tok_offset = arith.muli(b, tok, HC * HIDDEN, int32)
    row = arith.addi(b, tok_offset, h, int32)

    def compute_r(i):
        if i:
            r_choice = arith.addi(b, row, i * HIDDEN, int32)
        else:
            r_choice = row
        g_value = b.ld_bf16(g.residual, r_choice)
        return b.splat(g_value)

    r = [compute_r(i) for i in range(HC)]

    def post_at(j):
        tok_offset = arith.muli(b, tok, HC, int32)
        post_at_base = arith.addi(b, tok_offset, j, int32)
        return b.ld_f32(g.post, post_at_base)

    def comb_at(i, j):
        if comb_smem:
            return b.lds(SM_PC + 4 * (i * HC + j))
        tok_offset = arith.muli(b, tok, HC * HC, int32)
        tok_index = arith.addi(b, tok_offset, i * HC + j, int32)
        return b.ld_f32(g.comb, tok_index)

    # Only the reduced x and normalized comb depend on the ninth warp.
    # Issue independent loads after the PDL wait but before the CTA join.
    post = [post_at(j) for j in range(HC)]
    if x_smem:
        b.bar(0, COLS + 32)
        xh = b.from_bf16(b.lds(SM_XS, thread_id, 2, int16, 2))
    elif comb_smem:
        b.bar(1, COLS + 32)
    hin = b.splat(xh)
    rf = [None] * HC
    for j in range(0, HC, 2):
        j_pair = b.pair(post[j], post[j + 1])
        j_pair_2 = b.pair(comb_at(0, j), comb_at(0, j + 1))
        j_mul2 = b.mul2(j_pair_2, r[0])
        acc = fma_f32x2(b, j_pair, hin, j_mul2)
        for i in range(1, HC):
            i_pair = b.pair(comb_at(i, j), comb_at(i, j + 1))
            acc = fma_f32x2(b, i_pair, r[i], acc)
        lo, hi = b.unpair(acc)
        word = bf16x2(b, hi, lo)
        for jj, half in ((j, word), (j + 1, arith.shrui(b, word, 16, int32))):
            half_i16 = arith.cast(b, half, int16)
            row_index = arith.addi(b, row, jj * HIDDEN, int32)
            g_ptr = b.elem(g.residual_out, row_index, 2)
            b.st(half_i16, g_ptr, int16, alignment=2)
        rf[j], rf[j + 1] = bf16_halves(b, word)
    return rf


def emit_step_2a():
    """A kernel that only does the post-mix: params x, residual, post, comb, residual_out; grid (16, T), block 256."""
    b = _Builder([GLOBAL_PTR] * 5)
    g = _Buffers(*b.args[:4], residual_out=b.args[4])
    thread_x = b.read_thread_x()
    block_y = b.read_block_y()
    block_x = b.read_block_x()
    block_x_offset = arith.muli(b, block_x, COLS, int32)
    post_mix(b, g, block_y, arith.addi(b, block_x_offset, thread_x, int32), thread_x)
    return b.func("mhc_step2a", ftz=True, max_threads=COLS)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# Step 2b: mix dot products and Gram partials, warp ReduceScatter, 16 CTA cluster exchange, token scalars (post_out, comb logits)
# ---------------------------------------------------------------------------------------------------------------------------------------------

def _load_weights(b, g, h):
    """w[m][j] = fn[m * 4 * 4096 + j * 4096 + h], 96 loads (the weights of halops `load_weights`)"""
    base = b.elem(g.fn, h, 4)
    return [[b.ld(base, float32, (m * HC * HIDDEN + j * HIDDEN) * 4, alignment=4) for j in range(HC)] for m in range(MIX)]


def mix_partials(b, w, rf):
    """pv[0..33]: 24 mix dot products (f32x2 pairs of rows) and the 10 Gram entries rf[a] * rf[b], a <= b, as halops `post_residual_and_reduce`."""
    pv = [None] * PARTIALS
    s = [b.splat(rf[j]) for j in range(HC)]
    for m in range(0, MIX, 2):
        w_pair = b.pair(w[m][0], w[m + 1][0])
        acc = b.mul2(w_pair, s[0])
        for j in range(1, HC):
            w_pair = b.pair(w[m][j], w[m + 1][j])
            acc = fma_f32x2(b, w_pair, s[j], acc)
        pv[m], pv[m + 1] = b.unpair(acc)
    pairs = [(rf[x], rf[y]) for x in range(HC) for y in range(x, HC)]
    for n in range(0, GRAM, 2):
        (a0, b0) = pairs[n]
        (a1, b1) = pairs[n + 1]
        a0_pair = b.pair(a0, a1)
        b0_pair = b.pair(b0, b1)
        a0_mul2 = b.mul2(a0_pair, b0_pair)
        pv[MIX + n], pv[MIX + n + 1] = b.unpair(a0_mul2)
    return pv


def reduce_scatter(b, pv, lane):
    """halops ReduceScatter<34, 16>: five levels of (select, shfl.bfly, add.rn) and the per-lane index of the two values each lane ends with.
    Returns ([2 values], [2 indices (i32, -1 = none)])."""

    def compute_upper(mask):
        lane_masked = arith.andi(b, lane, mask, int32)
        return arith.cmpi(b, ICmp.NE, lane_masked, 0, int32)

    upper = {mask: compute_upper(mask) for _, mask, _ in RS_LEVELS}
    cur = pv
    for kn, mask, khalf in RS_LEVELS:
        nxt = []
        for k in range(khalf):
            lo = cur[k]
            hi = cur[khalf + k] if khalf + k < kn else b.f32(0.0)
            send = arith.select(b, upper[mask], lo, hi, float32)
            keep = arith.select(b, upper[mask], hi, lo, float32)
            send_shfl = b.shfl(nvvm.ShflKind.BFLY, send, mask)
            nxt.append(arith.addf(b, keep, send_shfl, float32))
        cur = nxt
    idx = []
    for k in range(2):
        q = b.i32(k)
        for kn, mask, khalf in reversed(RS_LEVELS):
            upper_selected = arith.select(b, upper[mask], b.i32(khalf), b.i32(0), int32)
            nq = arith.addi(b, q, upper_selected, int32)
            q_sge_0 = arith.cmpi(b, ICmp.SGE, q, 0, int32)
            nq_slt_kn = arith.cmpi(b, ICmp.SLT, nq, kn, int32)
            ok = arith.andi(b, q_sge_0, nq_slt_kn, int1)
            q = arith.select(b, ok, nq, b.i32(-1), int32)
        idx.append(q)
    return cur, idx


def _sigmoid_rn(b, x):
    """sigmoid_rn(x) = rcp.rn(1 + expf(-x)); the expf(-x) expansion is the one nvcc emits for libdevice `__nv_expf` under --use_fast_math."""
    # Preserve the exact binary32 coefficients used by libdevice range reduction.
    def coefficient(bits):
        return b.f32(struct.unpack(">f", struct.pack(">I", bits))[0])

    t = b.fma(x, coefficient(0xBBBB989D), b.f32(0.5))
    sat = saturate_ftz(b, t)
    j = b.fma(sat, coefficient(0x437C0000), coefficient(0x4B400001), nvvm.FPRoundingMode.RM)
    j_sum = arith.addf(b, j, coefficient(0xCB40007F), float32)
    n = arith.negf(b, j_sum, float32)
    r_const = coefficient(0xB2A57060)
    x_acc = b.fma(x, coefficient(0xBFB8AA3B), n)
    r = b.fma(x, r_const, x_acc)
    j_i32 = arith.bitcast(b, j, float32, int32)
    j_shifted = arith.shli(b, j_i32, 23, int32)
    scale = arith.bitcast(b, j_shifted, int32, float32)
    value_const = b.f32(1.0)
    r_exp = nvvm.ex2(b, r, float32, ftz=True)
    scale_product = arith.mulf(b, r_exp, scale, float32)
    r_sum = arith.addf(b, value_const, scale_product, float32)
    return rcp_rn_ftz(b, r_sum)


def _token_rms(b, rms_eps):
    """halops `token_rms`: 1 / (sqrt(sum of the Gram diagonal / (hc * hidden)) + eps), IEEE `sqrt.rn` and `rcp.rn`."""
    d = [b.lds(SM_TOT + 4 * (MIX + i)) for i in (0, 4, 7, 9)]          # the diagonal of the Gram matrix
    d_sum = arith.addf(b, d[0], d[1], float32)
    d_sum_2 = arith.addf(b, d[2], d[3], float32)
    c = arith.addf(b, d_sum, d_sum_2, float32)
    ms = arith.mulf(b, c, b.f32(1.0 / (HC * HIDDEN)), float32)
    ms_sqrt = nvvm.sqrt(b, ms, nvvm.FPRoundingMode.RN, float32, ftz=True)
    rms_eps_sum = arith.addf(b, ms_sqrt, rms_eps, float32)
    return rcp_rn_ftz(b, rms_eps_sum)


def _logit(b, rms, k):
    """the comb logit k (i32 value or int) of the token: fma(rms * tot[8 + k], hcs[2], hcb[8 + k])"""
    if isinstance(k, int):
        offset = 4 * (2 * HC + k)
        tot_k = b.lds(SM_TOT + offset)
        hcb_k = b.lds(SM_HCB + offset)
    else:
        tot_k = b.lds(SM_TOT + 8 * HC, k)
        hcb_k = b.lds(SM_HCB + 8 * HC, k)
    rms_times_tot_k = arith.mulf(b, rms, tot_k, float32)
    value_value = b.lds(SM_HCS + 8)
    return b.fma(rms_times_tot_k, value_value, hcb_k)


def token_scalars(b, lane, rms_eps, pre_eps, norm_eps):
    """halops `token_scalars` for one token: returns (rms, s, pre[0..3], rn_arg, q, j, is_post). All lanes compute, lanes 0..7 matter:
    lane q: j = q % 4, is_post = q >= 4."""
    rms = _token_rms(b, rms_eps)
    q = arith.andi(b, lane, 7, int32)
    j = arith.andi(b, lane, 3, int32)
    is_post = arith.cmpi(b, ICmp.UGE, q, 4, int32)
    is_post_selected = arith.select(b, is_post, b.i32(HC), b.i32(0), int32)
    e = arith.addi(b, is_post_selected, j, int32)      # index into tot / hcb: j or 4 + j
    is_post_selected = arith.select(b, is_post, b.i32(1), b.i32(0), int32)
    hcs_e = b.lds(SM_HCS, is_post_selected)
    sm_tot_value = b.lds(SM_TOT, e)
    rms_product = arith.mulf(b, rms, sm_tot_value, float32)
    sm_hcb_value = b.lds(SM_HCB, e)
    s = _sigmoid_rn(b, b.fma(rms_product, hcs_e, sm_hcb_value))
    pre_j = arith.addf(b, s, pre_eps, float32)
    pre = [b.shfl(nvvm.ShflKind.IDX, pre_j, k) for k in range(HC)]
    ysq = b.f32(0.0)
    for x in range(HC):
        for y in range(HC):
            lo = min(x, y)
            hi = max(x, y)
            gram = b.lds(SM_TOT + 4 * (MIX + lo * HC - lo * (lo - 1) // 2 + hi - lo))
            pre_times_gram = arith.mulf(b, pre[x], gram, float32)
            ysq = b.fma(pre_times_gram, pre[y], ysq)
    ysq_product = arith.mulf(b, ysq, b.f32(1.0 / HIDDEN), float32)
    rn_arg = arith.addf(b, ysq_product, norm_eps, float32)
    return _Token(rms, s, pre, rn_arg, q, j, is_post)


def emit_mhc(plan):
    problem = plan.problem
    quant, pdl = plan.quant, plan.pdl
    world, comb_logits, sinkhorn = problem.world, problem.comb_logits, not problem.return_logits
    ar = world > 0
    normalize = sinkhorn or comb_logits
    extra = plan.schedule.extra_warp
    pointers = plan.tensors
    tensor_count = pointers - int(ar)
    params = 6 if normalize else 4
    exchange_params = 4 + world if ar else 0
    b = _Builder([GLOBAL_PTR] * pointers + [int64] * (params + exchange_params),
                 workgroup=[SMEM], workgroup_attrs=[llvm.alignment_attr(16)])
    g = _Buffers(*b.args[:tensor_count], counters=b.args[tensor_count] if ar else None)
    # Launcher passes each FP32 bit pattern and the iteration count in a 64-bit slot.
    bits = [arith.cast(b, arg, int32) for arg in b.args[pointers:pointers + params]]
    values = [arith.bitcast(b, word, int32, float32) for word in (bits[:-1] if normalize else bits)]
    fp = _Scalars(*values, repeat=bits[-1] if normalize else None)
    exchange = b.args[pointers + params:]
    arp = _Exchange(*exchange[:4], tuple(exchange[4:])) if ar else None
    b.bind_smem()
    thread_x = b.read_thread_x()
    cluster_rank = b.read_cluster_rank()
    block_y = b.read_block_y()
    rank_offset = arith.muli(b, cluster_rank, COLS, int32)
    h = arith.addi(b, rank_offset, thread_x, int32)
    lane = arith.andi(b, thread_x, 31, int32)

    def init_barriers():
        sm_bar_ptr = b.sh(SM_BAR)
        nvvm.mbarrier_init(b, sm_bar_ptr, b.i32(1))
        if sinkhorn:
            sm_totbar_ptr = b.sh(SM_TOTBAR)
            nvvm.mbarrier_init(b, sm_totbar_ptr, b.i32(1))
        sm_bar_ptr = b.sh(SM_BAR)
        nvvm.mbarrier_arrive_expect_tx(b, sm_bar_ptr, b.i32(CLUSTER * PAD * 4))
        nvvm.fence_mbarrier_init(b)
    b.when(arith.cmpi(b, ICmp.EQ, thread_x, 0, int32), init_barriers)

    def emit_sts():
        value_const = b.f32(0.0)
        thread_id_high = arith.shrui(b, thread_x, 1, int32)
        pad_offset = arith.muli(b, thread_id_high, PAD, int32)
        thread_id_masked = arith.andi(b, thread_x, 1, int32)
        thread_id_index = arith.addi(b, pad_offset, thread_id_masked, int32)
        return b.sts(value_const, SM_RED + PARTIALS * 4, thread_id_index)

    b.when(arith.cmpi(b, ICmp.ULT, thread_x, 16, int32), emit_sts)

    def emit_sts():
        g_value = b.ld_f32(g.hc_scale, thread_x)
        return b.sts(g_value, SM_HCS, thread_x)

    b.when(arith.cmpi(b, ICmp.ULT, thread_x, 3, int32), emit_sts)

    def emit_sts():
        g_value = b.ld_f32(g.hc_base, thread_x)
        return b.sts(g_value, SM_HCB, thread_x)

    b.when(arith.cmpi(b, ICmp.ULT, thread_x, MIX, int32), emit_sts)
    nvvm.cluster_arrive_relaxed(b, aligned=True)

    def compute():
        # the static weights are loaded before `griddepcontrol.wait`, x, residual, post and comb (written by the previous kernel) after
        if quant:
            g_ptr = b.elem(g.norm_weight, h, 2)
            wn = b.ld(g_ptr, int16, alignment=2, invariant=True)
        else:
            wn = None
        if ar:
            w = _ar_front(b, g, arp, thread_x, block_y, cluster_rank, h, pdl, world)
        else:
            w = _load_weights(b, g, h)
            if pdl:
                b.pdl_wait()
        rf = post_mix(b, g, block_y, h, thread_x, comb_smem=comb_logits, x_smem=ar)
        vals, idx = reduce_scatter(b, mix_partials(b, w, rf), lane)
        wid = arith.shrui(b, thread_x, 5, int32)
        for k in range(2):

            def emit_sts(k=k):
                wid_offset = arith.muli(b, wid, PAD, int32)
                idx_index = arith.addi(b, wid_offset, idx[k], int32)
                return b.sts(vals[k], SM_RED, idx_index)

            b.when(arith.cmpi(b, ICmp.SGE, idx[k], 0, int32), emit_sts)
        b.bar(8, COLS)
        nvvm.cluster_wait(b, aligned=True)
        _exchange(b, thread_x, cluster_rank, pdl and not ar, sinkhorn)
        sc = token_scalars(b, lane, fp.rms_eps, fp.pre_eps, fp.norm_eps)
        _store_scalars(b, g, block_y, thread_x, cluster_rank, sc, fp, logits=not sinkhorn)
        if quant:
            norm_quant(b, g, block_y, h, lane, rf, sc, wn)
        nvvm.cluster_wait(b, aligned=True)

    if extra:
        b.if_(arith.cmpi(b, ICmp.ULT, thread_x, COLS, int32), compute, lambda: _extra_warp(b, g, thread_x, block_y, cluster_rank, lane, fp, pdl, sinkhorn, comb_logits, arp, world))
    else:
        compute()
    return b.func(plan.name, ftz=True, max_threads=plan.block[0], cluster=(plan.grid[0], 1, 1),
                  max_registers=plan.max_registers or None)


def _exchange(b, thread_id, rank, pdl=False, totbar=False):
    """Cross-warp sum of the per-warp partials (wi = 1..7, f32x2 chain), st.async of each float4 to its destination CTA, wait for the 16 x 9 float4
    that arrive here, then the 16-rank sum (r = 1..15, add.rn.ftz) into tot. Threads 0..143 send (dst = thread_id % 16, quad k = thread_id / 16), 0..33 sum."""
    def send():
        dst = arith.andi(b, thread_id, 15, int32)
        k = arith.shrui(b, thread_id, 4, int32)
        lo = None
        hi = None
        for wi in range(WARPS):
            v = b.lds(SM_RED + wi * PAD * 4, k, 16, float32x4, 16)
            e = [vector.extract(b, v, [i], float32x4, float32) for i in range(4)]
            l2 = b.pair(e[0], e[1])
            h2 = b.pair(e[2], e[3])
            if wi == 0:
                lo = l2
                hi = h2
            else:
                lo = b.add2(lo, l2)
                hi = b.add2(hi, h2)
        rank_offset = arith.muli(b, rank, PAD * 4, int32)
        k_offset = arith.muli(b, k, 16, int32)
        remote_base = arith.addi(b, rank_offset, k_offset, int32)
        sm_cl_ptr = b.sh(SM_CL, remote_base, 1)
        remote = nvvm.mapa(b, sm_cl_ptr, dst)
        sm_bar_ptr = b.sh(SM_BAR)
        bar = nvvm.mapa(b, sm_bar_ptr, dst)
        # one 16 byte st.async: nvvm.store.async.shared has the 16 byte form only from PTX 9.2 (the driver JIT takes up to 9.0),
        # and two 8 byte stores cost 0.25 us on the exchange

        def r32(p):
            p_addr = llvm.ptrtoint(b, p, CLUSTER_PTR, int64)
            return arith.cast(b, p_addr, int32, src=int64)

        b.store_cluster_f32x4(r32(remote), [*b.unpair(lo), *b.unpair(hi)], r32(bar))
    b.when(arith.cmpi(b, ICmp.ULT, thread_id, CLUSTER * PAD // 4, int32), send)
    b.wait_cluster_parity0(b.sh(SM_BAR))

    def total():
        s = b.lds(SM_CL, thread_id)
        for r in range(1, CLUSTER):
            thread_id_value = b.lds(SM_CL + r * PAD * 4, thread_id)
            s = arith.addf(b, s, thread_id_value, float32)
        b.sts(s, SM_TOT, thread_id)
    b.when(arith.cmpi(b, ICmp.ULT, thread_id, PARTIALS, int32), total)
    nvvm.cluster_arrive_relaxed(b, aligned=True)
    b.bar(8, COLS)
    if totbar:                                            # the totals are final: release the 9th warp

        def emit_mbarrier_arrive():
            sm_totbar_ptr = b.sh(SM_TOTBAR)
            nvvm.mbarrier_arrive(b, sm_totbar_ptr)

        b.when(arith.cmpi(b, ICmp.EQ, thread_id, 0, int32), emit_mbarrier_arrive)
    if pdl:
        b.pdl_launch()                                    # as halops: after the totals are final, before the token scalars and the output stores


def _store_scalars(b, g, tok, thread_id, rank, sc, fp, logits=True):
    """Rank 0, threads 0..7 (warp 0, lanes 0..7) store post_out (is_post lanes: s * post_mult) and the comb logits fma(rms * tot, hcs[2], hcb)."""
    def store():
        po = arith.mulf(b, sc.sigmoid, fp.post_mult, float32)

        def emit_st():
            tok_offset = arith.muli(b, tok, HC, int32)
            sc_index = arith.addi(b, tok_offset, sc.j, int32)
            g_ptr = b.elem(g.post_out, sc_index, 4)
            return b.st(po, g_ptr, float32, alignment=4)

        b.when(sc.is_post, emit_st)
        for kk in range(2 if logits else 0):          # without `logits` mix_out is written by the 9th warp (the Sinkhorn result)
            k = arith.addi(b, sc.q, kk * 8, int32)
            comb_logit = _logit(b, sc.rms, k)
            tok_offset = arith.muli(b, tok, HC * HC, int32)
            k_index = arith.addi(b, tok_offset, k, int32)
            g_ptr = b.elem(g.mix_out, k_index, 4)
            b.st(comb_logit, g_ptr, float32, alignment=4)
    thread_id_lt = arith.cmpi(b, ICmp.ULT, thread_id, 8, int32)
    rank_eq = arith.cmpi(b, ICmp.EQ, rank, 0, int32)
    b.when(arith.andi(b, thread_id_lt, rank_eq, int1), store)


def norm_quant(b, g, tok, h, lane, rf, sc, wn16):
    """halops `norm_quant_out`: y = sum_j pre[j] * rf[j] (mul, then fma), bf16, * rsqrt(mean(y^2 pre-weighted) + eps) * norm_weight, bf16 -> layer_out;
    then the MXFP8 group of the 32 lanes of the warp: amax by xor shuffles, UE8M0 scale by the integer rule of `mxfp8::scale_of_exp8` / `multiplier_bits`,
    q = e4m3(clamp(o * 2^(127 - e))). wn16: the norm_weight of column h (bf16 bits), loaded with the static weights."""
    from aic.importer.mhc.compute import scale_exponent

    pre = sc.pre
    y = arith.mulf(b, pre[0], rf[0], float32)
    for j in range(1, HC):
        y = b.fma(pre[j], rf[j], y)
    rn = nvvm.rsqrt(b, sc.rn_arg, float32, ftz=True)
    y_from_bf16 = b.from_bf16(b.to_bf16(y))
    rn_product = arith.mulf(b, y_from_bf16, rn, float32)
    wn16_from_bf16 = b.from_bf16(wn16)
    out16 = b.to_bf16(arith.mulf(b, rn_product, wn16_from_bf16, float32))
    tok_offset = arith.muli(b, tok, HIDDEN, int32)
    oi = arith.addi(b, tok_offset, h, int32)
    g_ptr = b.elem(g.layer_out, oi, 2)
    b.st(out16, g_ptr, int16, alignment=2)
    o = b.from_bf16(out16)
    amax = math.absf(b, o, float32)
    for m in (16, 8, 4, 2, 1):
        amax_shfl = b.shfl(nvvm.ShflKind.BFLY, amax, m)
        amax = ftz_max(b, amax, amax_shfl)
    lo16 = arith.cast(b, b.to_bf16(amax), int32, src=int16)
    lo16_shifted = arith.shli(b, lo16, 16, int32)
    word = arith.ori(b, lo16, lo16_shifted, int32)
    e = scale_exponent(b, word)
    scale_bias_bits = b.i32(2130706432)
    e_shifted = arith.shli(b, e, 23, int32)
    e_delta = arith.subi(b, scale_bias_bits, e_shifted, int32)
    inv = arith.bitcast(b, e_delta, int32, float32)
    o_times_inv = arith.mulf(b, o, inv, float32)
    o_max = ftz_max(b, o_times_inv, b.f32(-448.0))
    v = ftz_min(b, o_max, b.f32(448.0))
    q16 = nvvm.convert_f32x2_to_f8x2(b, b.f32(0.0), v, rnd=nvvm.FPRoundingMode.RN, sat=nvvm.SaturationMode.SATFINITE)
    q16_i8 = arith.cast(b, q16, int8, src=int16)
    g_ptr = b.elem(g.q_out, oi, 1)
    b.st(q16_i8, g_ptr, int8, alignment=1)
    tok_offset = arith.muli(b, tok, HIDDEN // 32, int32)
    h_high = arith.shrui(b, h, 5, int32)
    sf_base = arith.addi(b, tok_offset, h_high, int32)
    sf = b.elem(g.sf_out, sf_base, 1)

    def emit_st():
        e_i8 = arith.cast(b, e, int8)
        return b.st(e_i8, sf, int8, alignment=1)

    b.when(arith.cmpi(b, ICmp.EQ, lane, 0, int32), emit_st)


def _row_pass(b, V, eps, epsv, first):
    """halops `sinkhorn_row_pass<4>` on the 8 pairs V: per row the two pairs are added, the halves summed, 1 / sum (+ eps unless first)."""
    out = list(V)
    for i in range(HC):
        a0 = V[2 * i]
        a1 = V[2 * i + 1]
        a0_add2 = b.add2(a0, a1)
        a0_unpair = b.unpair(a0_add2)
        s = arith.addf(b, *a0_unpair, float32)
        if not first:
            s = arith.addf(b, s, eps, float32)
        inv2_rcp_approx_ftz_f = nvvm.rcp_approx_ftz_f(b, s)
        inv2 = b.splat(inv2_rcp_approx_ftz_f)
        if first:
            out[2 * i] = fma_f32x2(b, a0, inv2, epsv)
            out[2 * i + 1] = fma_f32x2(b, a1, inv2, epsv)
        else:
            out[2 * i] = b.mul2(a0, inv2)
            out[2 * i + 1] = b.mul2(a1, inv2)
    return out


def _col_pass(b, V, epsv):
    """halops `sinkhorn_col_pass<4>`: per column pair h, the four rows are added (0+2, 1+3, then 0+1), + eps, 1 / sum per half, every row scaled."""
    out = list(V)
    for h in range(2):
        a = [V[2 * i + h] for i in range(HC)]
        a_add2 = b.add2(a[0], a[2])
        a_add2_2 = b.add2(a[1], a[3])
        a_add2_3 = b.add2(a_add2, a_add2_2)
        a_add2_4 = b.add2(a_add2_3, epsv)
        x, y = b.unpair(a_add2_4)
        x_rcp_approx_ftz_f = nvvm.rcp_approx_ftz_f(b, x)
        y_rcp_approx_ftz_f = nvvm.rcp_approx_ftz_f(b, y)
        inv = b.pair(x_rcp_approx_ftz_f, y_rcp_approx_ftz_f)
        for i in range(HC):
            out[2 * i + h] = b.mul2(a[i], inv)
    return out


def sinkhorn(b, c, eps, repeat):
    """halops `mhc::sinkhorn<4, true>` (exp2 form) of the 16 logits c; `repeat` (i32, >= 1) passes. Returns the 16 results."""
    e = []
    for i in range(HC):
        row = c[4 * i:4 * i + 4]
        row_max = ftz_max(b, row[0], row[1])
        row_max_2 = ftz_max(b, row[2], row[3])
        rmax = ftz_max(b, row_max, row_max_2)

        def compute_e(x):
            x_minus_rmax = arith.subf(b, x, rmax, float32)
            x_product = arith.mulf(b, x_minus_rmax, b.f32(1.4426950408889634), float32)
            return nvvm.ex2(b, x_product, float32, ftz=True)

        e += [compute_e(x) for x in row]
    epsv = b.splat(eps)
    V = _col_pass(b, _row_pass(b, [b.pair(e[2 * k], e[2 * k + 1]) for k in range(HC * HC // 2)], eps, epsv, True), epsv)
    V = b.for_(b.i32(1), repeat, b.i32(1), lambda _, *V: _col_pass(b, _row_pass(b, V, eps, epsv, False), epsv),
               iter_args=[(v, float32x2) for v in V], ty=int32)
    return [x for v in V for x in b.unpair(v)]


def _extra_warp(b, g, thread_id, tok, rank, lane, fp, pdl, sinkhorn_out, comb_logits, arp=None, world=0):
    """The 9th warp of halops. comb_logits: after `griddepcontrol.wait` lane 0 normalizes the input comb (logits) of its token into shared memory and
    joins the 288 thread barrier. sinkhorn_out: after the cluster's totals are final, lane 0 of rank 0's CTA turns the comb logits of its token into
    comb_out."""
    if pdl and (comb_logits or world):
        b.pdl_wait()
    if world:
        caddr, poff = _ar_phase(b, g, arp, tok, rank, world)
    if comb_logits:
        def normalize():
            tok_offset = arith.muli(b, tok, HC * HC, int32)
            base = b.elem(g.comb, tok_offset, 4)
            rows = [b.ld(base, float32x4, 16 * k, alignment=16) for k in range(HC)]
            c = [vector.extract(b, row, [i], float32x4, float32) for row in rows for i in range(HC)]
            for k, v in enumerate(sinkhorn(b, c, fp.sk_eps, fp.repeat)):
                b.sts(v, SM_PC + 4 * k)
        b.when(arith.cmpi(b, ICmp.EQ, lane, 0, int32), normalize)
        if not world:
            b.bar(1, COLS + 32)
    if world:
        b.bar(0, COLS + 32)
        _ar_clear(b, arp, tok, rank, lane, caddr, poff, world)
    nvvm.cluster_wait(b, aligned=True)
    nvvm.cluster_arrive_relaxed(b, aligned=True)
    if not sinkhorn_out:
        nvvm.cluster_wait(b, aligned=True)
        return
    b.wait_cluster_parity0(b.sh(SM_TOTBAR))

    def comb_out():
        rms = _token_rms(b, fp.rms_eps)
        res = sinkhorn(b, [_logit(b, rms, k) for k in range(HC * HC)], fp.sk_eps, fp.repeat)
        tok_offset = arith.muli(b, tok, HC * HC, int32)
        base = b.elem(g.mix_out, tok_offset, 4)
        for k in range(HC):
            row = vector.from_elements(b, res[k * HC:(k + 1) * HC], float32x4)
            b.st(row, base, float32x4, 16 * k, alignment=16)
    lane_eq = arith.cmpi(b, ICmp.EQ, lane, 0, int32)
    rank_eq = arith.cmpi(b, ICmp.EQ, rank, 0, int32)
    b.when(arith.andi(b, lane_eq, rank_eq, int1), comb_out)
    nvvm.cluster_wait(b, aligned=True)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# Step 4: the fused all-reduce of x
# ---------------------------------------------------------------------------------------------------------------------------------------------

def _st_sys(b, addr, v):
    """Publish and clear the same four system-scope words polled below."""
    b.store_relaxed_sys(llvm.inttoptr(b, addr, int64, GLOBAL_PTR), v)


def _ld_sys(b, addr):
    return b.load_relaxed_sys(llvm.inttoptr(b, addr, int64, GLOBAL_PTR))


def _bump(b, pointer):
    """red.global.add.u32 [pointer], 1 (relaxed, gpu scope)"""
    llvm.atomicrmw(b, llvm.AtomicBinOp.ADD, pointer, b.i32(1), llvm.AtomicOrdering.MONOTONIC, int32, GLOBAL_PTR,
                   syncscope=llvm.SyncScope.DEVICE)


def _add64(b, *xs):
    acc = xs[0]
    for x in xs[1:]:
        acc = arith.addi(b, acc, x, int64)
    return acc


def _ar_phase(b, g, arp, tok, rank, world):
    """caddr = &counters[blk] and the byte offset of the buffer half of this call: (counters[blk] & 1) * world * slot_bytes (i64)."""
    tok_offset = arith.muli(b, tok, CLUSTER, int32)
    caddr_base = arith.addi(b, tok_offset, rank, int32)
    caddr = b.elem(g.counters, caddr_base, 4)
    caddr_value = b.ld(caddr, int32, alignment=4)
    caddr_masked = arith.andi(b, caddr_value, 1, int32)
    phase = arith.cast(b, caddr_masked, int64)
    arp_offset = arith.muli(b, arp.slot_bytes, world, int64)
    return (caddr, arith.muli(b, phase, arp_offset, int64))


def _ar_voff(b, tok, rank, k):
    """byte offset of the 16 byte vector (token tok, columns rank * 256 + 8 * k ..) in a slot: ((tok * 4096 + col0 + 8 * k) / 8) * 16 (i64)."""
    rank_offset = arith.muli(b, rank, COLS // 8, int32)
    tok_offset = arith.muli(b, tok, HIDDEN // 8, int32)
    vid_base = arith.addi(b, tok_offset, k, int32)
    vid = arith.addi(b, rank_offset, vid_base, int32)
    vid_i64 = arith.cast(b, vid, int64)
    return arith.muli(b, vid_i64, 16, int64)


def _slot(b, arp, s, base):
    """slot s of the vector at `base` (i64): base + slot_bytes * s"""
    if s:
        arp_offset = arith.muli(b, arp.slot_bytes, s, int64)
        return _add64(b, arp_offset, base)
    else:
        return base


def _ar_clear(b, arp, tok, rank, lane, caddr, poff, world):
    """9th warp after the barrier: bump the phase counter, clear the half of the buffer that was read in this call (all `world` slots of this vector)."""
    b.when(arith.cmpi(b, ICmp.EQ, lane, 0, int32), lambda: _bump(b, caddr))
    base = _add64(b, arp.own, poff, _ar_voff(b, tok, rank, lane))
    zero = [b.i32(0)] * 4
    for s in range(world):
        _st_sys(b, _slot(b, arp, s, base), zero)


def _ar_front(b, g, arp, thread_id, tok, rank, h, pdl, world):
    """Compute threads before the post-mix (halops `kFuseAR`): after `griddepcontrol.wait` the 32 pushers send their x vector to every rank's slot
    `rank` (relaxed system scope stores), release the dependents, then poll their own buffer until all `world` slots are written (no word of a pushed
    vector is zero: zero words are sent as 0x8000) and sum them in rank order in fp32 into the shared slice xs. The other threads wait on named
    barrier 8 for the pushers (so the pushes are issued first), bump the counters of the unused CTAs, and load the weights. Then post_mix joins the ninth warp on
    barrier 0 (288 threads, with the 9th warp). Returns the weights."""
    if pdl:
        b.pdl_wait()

    def push():
        _, poff = _ar_phase(b, g, arp, tok, rank, world)
        voff = _ar_voff(b, tok, rank, thread_id)

        def load_x_words():
            g_ptr = b.gep(g.layer, voff)
            g_value = b.ld(g_ptr, int32x4, alignment=16)
            return words(b, g_value)

        x = [sanitize(b, v) for v in load_x_words()]
        arp_offset = arith.muli(b, arp.tp_rank, arp.slot_bytes, int64)
        src = _add64(b, arp_offset, poff, voff)
        for d in range(world):
            _st_sys(b, _add64(b, arp.peers[d], src), x)
        if pdl:
            b.pdl_launch()
        nvvm.barrier_arrive(b, b.i32(COLS), barrier_id=b.i32(8))
        w = _load_weights(b, g, h)
        own = _add64(b, arp.own, poff, voff)
        slots = [_slot(b, arp, s, own) for s in range(world)]

        def poll():
            got = [v for a in slots for v in _ld_sys(b, a)]
            pending = arith.cmpi(b, ICmp.EQ, got[0], 0, int32)
            for v in got[1:]:
                v_eq = arith.cmpi(b, ICmp.EQ, v, 0, int32)
                pending = arith.ori(b, pending, v_eq, int1)
            return (pending, *got)
        got = b.while_(poll, lambda *_: (), result_types=[int32] * (4 * world))
        out = []
        for j in range(4):
            acc = None
            for s in range(world):
                got_halves = bf16_halves(b, got[4 * s + j])
                pr = b.pair(*got_halves)
                acc = pr if acc is None else b.add2(acc, pr)
            lo, hi = b.unpair(acc)
            out.append(bf16x2(b, hi, lo))
        out_vec = vector.from_elements(b, out, int32x4)
        b.sts(out_vec, SM_XS, thread_id, 16, int32x4, 16)
        return [v for row in w for v in row]

    def nonpush():
        # Let the communication warp publish its data before issuing weight loads.
        b.bar(8, COLS)
        weights = _load_weights(b, g, h)

        def bump_unused():
            # the CTA with blk == 0 bumps the phase counters of the CTAs this launch does not use (so every call flips the parity of all of them)
            n = arith.cast(b, arp.num_counters, int32)
            grid_size_y = b.read_grid_size_y()
            nctaid_y_offset = arith.muli(b, grid_size_y, CLUSTER, int32)
            thread_id_minus_32 = arith.subi(b, thread_id, 32, int32)
            first = arith.addi(b, nctaid_y_offset, thread_id_minus_32, int32)

            def step(i):
                _bump(b, b.elem(g.counters, i, 4))
                return (arith.addi(b, i, COLS - 32, int32),)
            b.while_(lambda i: (arith.cmpi(b, ICmp.ULT, i, n, int32), i), step, inits=[(first, int32)], result_types=[int32])
        tok_bits = arith.ori(b, tok, rank, int32)
        b.when(arith.cmpi(b, ICmp.EQ, tok_bits, 0, int32), bump_unused)
        return [v for row in weights for v in row]

    flat = b.if_(arith.cmpi(b, ICmp.ULT, thread_id, 32, int32), push, nonpush, result_types=[float32] * (MIX * HC))
    return [flat[m * HC:(m + 1) * HC] for m in range(MIX)]
