"""Fused tail of the decode forward as one kernel: the last layer's mHC post-mix, the DSPARK aux mean over the hc streams, the hc_head (sum of squares,
4 mixes, sigmoid gate, weighted sum over the streams) and the final rms_norm. It replaces `halops_mhc_post_hc_mean`, `module_hc_post` (tilelang),
`fused_hc_head` (triton) and the final rms_norm. See tests/ops/hc_tail_ref.py for the outside-sqrt reference.

One CTA per token, H / 8 threads (512 for H = 4096), 8 columns (16 bytes of bf16) per thread, everything unrolled:
  before `griddepcontrol.wait`   the static parameters only: fn rows of streams 0 and 1 into registers, L2 prefetch of the rest, scale, base, norm weight
  post-mix       mix[o] = bf16(fma(comb[3,o], r3, fma(comb[2,o], r2, fma(comb[1,o], r1, fma(comb[0,o], r0, post[o] * x))))), the arithmetic of
                 halops mhc_post_hc_mean; aux = bf16(((0 + mix0) + mix1 + mix2 + mix3) * 0.25), written when aux is wanted. The post-mix itself stays in
                 registers (packed bf16x2): it is not a result of the graph, so it is never written to memory
  hc_head        per-thread partial sum of squares and of the 4 dot products with fn, one block reduction (shuffles, then one partial per warp in shared memory
                 summed in a fixed order), then the scalar math of the triton kernel and y[c] = sum_o pre[o] * mix[o][c], rounded to bf16
  rms_norm       sum of squares of the rounded y, a second block reduction, out = bf16((y * rsqrt(mean + eps)) * w)
The fp32 sums are in a different order than the triton kernel's and torch's, so y and out can differ from the reference in the last bit of an
fp32 value; whether that flips a bf16 result is measured in tests/ops/test_hc_tail_kernel.py, not assumed.

`griddepcontrol.launch_dependents` is issued after the stores. Launched with `Launcher(pdl=True)`."""
from aic.core.codegen.dtypes import (
    GLOBAL_PTR, SHARED_PTR, float32, float32x4, int32, int32x4, vector as vector_type,
)
from aic.core.codegen.nvgpu.common.intrinsics import bf16x2
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.nvgpu.common.memory import byte_offset
from aic.core.codegen.packing import bf16_halves, words
from aic.core.dialects import arith, nvvm, vector
from aic.core.dialects.arith import ICmp
from aic.problems.mhc.tail import HC, HcTailProblem
from aic.core.codegen.nvgpu.sm100.mhc.lowering import lower_hc_tail


def _block_sum(b, vals, smem, warp, lane, nw, off):
    """Sum each f32 in `vals` over the whole block; every thread gets the same bits. Warp shuffles, then lane 0 of each warp stores its partials at
    smem + off + warp * 32 + 4 * j, and every thread adds the nw partials of each value in warp order."""
    sums = []
    for v in vals:
        for d in (16, 8, 4, 2, 1):
            v_peer = nvvm.shfl_sync(b, nvvm.ShflKind.BFLY, b.i32(-1), v, b.i32(d), b.i32(31), float32)
            v = arith.addf(b, v, v_peer, float32)
        sums.append(v)
    if nw == 1:
        return sums
    warp_scaled = arith.shli(b, warp, 5, int32)
    row = b.gep(smem, warp_scaled, int32, pointer_type=SHARED_PTR)

    def store():
        for j, v in enumerate(sums):
            b.st(v, row, float32, off + 4 * j, alignment=4, pointer_type=SHARED_PTR)
    b.if_(arith.cmpi(b, ICmp.EQ, lane, 0, int32), store)
    nvvm.barrier(b)
    tot = []
    for j in range(len(vals)):
        acc = None
        for ws in range(nw):
            x = b.ld(smem, float32, off + ws * 32 + 4 * j, alignment=4, pointer_type=SHARED_PTR)
            acc = x if acc is None else arith.addf(b, acc, x, float32)
        tot.append(acc)
    return tot


def gen_hc_tail_kernel(H=4096, aux=True, norm_eps=1e-6, hc_eps=1e-6, rms_eps=1e-6, pdl=True, variant=None, name="hc_tail"):
    """The gpu.func text. Arguments (all !llvm.ptr<1>): residual [T,4,H] bf16, x [T,H] bf16, post [T,4] f32, comb [T,4,4] f32, fn [4, 4H] f32, scale [1] f32,
    base [4] f32, norm weight [H] bf16, out [T,H] bf16, aux [T,H] bf16 (not touched without aux)."""
    plan = lower_hc_tail(HcTailProblem(1, H, aux, norm_eps, hc_eps, rms_eps), pdl, variant=variant)
    return _emit(plan, name)


def _emit(plan, name):
    problem = plan.problem
    H, aux, pdl = problem.H, problem.aux, plan.schedule.pdl
    norm_eps, hc_eps, rms_eps = problem.norm_eps, problem.hc_eps, problem.rms_eps
    NT = plan.schedule.threads
    K = HC * H
    nw = NT // 32
    if problem.mhc:
        b = KernelBuilder([GLOBAL_PTR] * (9 if problem.with_post else 6))
        if problem.with_post:
            X, RES, POST, COMB, FN, SCALE, BASE, W, OUT = b.args
        else:
            RES, FN, SCALE, BASE, W, OUT = b.args
    else:
        b = KernelBuilder([GLOBAL_PTR] * 10)
        RES, X, POST, COMB, FN, SCALE, BASE, W, OUT, AUX = b.args
    f = b.f32
    thread_x = b.read_thread_x()
    block_x = b.read_block_x()
    warp = arith.shrui(b, thread_x, 5, int32)
    lane = arith.andi(b, thread_x, 31, int32)
    smem = b.smem_ptr(plan.smem) if nw > 1 else None

    def at(pointer, tokstride, colstride):
        if tokstride:
            cta_i64 = byte_offset(b, block_x, tokstride)
            pointer = b.gep(pointer, cta_i64)
        if colstride:
            thread_id_i64 = byte_offset(b, thread_x, colstride)
            return b.gep(pointer, thread_id_i64)
        else:
            return pointer
    vec4 = lambda pointer, ty, off=0, **kw: b.ld(pointer, vector_type(4, ty), off, alignment=16, **kw)
    floats = lambda vec: [vector.extract(b, vec, [k], float32x4, float32) for k in range(4)]
    fn_a = at(FN, 0, 32)

    def load_fn(o):                      # fn[m, o * H + 8 thread_id .. +7] for the 4 rows m
        return [floats(vec4(fn_a, float32, (m * K + o * H) * 4, invariant=True)) + floats(vec4(fn_a, float32, (m * K + o * H) * 4 + 16, invariant=True))
                for m in range(HC)]

    # ---- static parameters: independent of the previous kernel, read before the wait
    depth = plan.schedule.preload
    fnr = {i: load_fn(i) for i in range(depth)}
    for o in range(depth, HC):
        for m in range(HC):
            fn_a_ptr = b.gep(fn_a, (m * K + o * H) * 4)
            nvvm.prefetch(b, fn_a_ptr, GLOBAL_PTR, level=nvvm.PrefetchCacheLevel.L2)
    scale = b.ld(SCALE, float32, alignment=4, invariant=True)
    bs = floats(vec4(BASE, float32, invariant=True))
    w_at = at(W, 0, 16)
    w_vec4 = vec4(w_at, int32, invariant=True)
    ww = words(b, w_vec4)
    if pdl:
        nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)
    # ---- inputs written by the previous kernel
    if problem.with_post:
        post_at = at(POST, 16, 0)
        post = floats(vec4(post_at, float32))
        ca = at(COMB, 64, 0)
        comb = [c for q in range(4) for c in floats(vec4(ca, float32, 16 * q))]
        x_at = at(X, H * 2, 16)
        x_vec4 = vec4(x_at, int32)
        xw = words(b, x_vec4)
    ra = at(RES, HC * H * 2, 16)

    def compute_rw(i):
        ra_vec4 = vec4(ra, int32, i * H * 2)
        return words(b, ra_vec4)

    rw = [compute_rw(i) for i in range(HC)]
    # ---- post-mix, in the arithmetic of halops mhc_post_hc_mean; pk[o][q] = bf16x2 of columns 2q (low), 2q + 1 (high)
    pk = rw
    if problem.with_post:
        pk = [[None] * 4 for _ in range(HC)]
        for q in range(4):
            xf = bf16_halves(b, xw[q])
            rf = [bf16_halves(b, rw[i][q]) for i in range(HC)]
            for o in range(HC):
                accs = []
                for k in (0, 1):
                    if problem.mhc:
                        first = arith.mulf(b, comb[o], rf[0][k], float32)
                        acc = nvvm.fma(b, post[o], xf[k], first, nvvm.FPRoundingMode.RN, float32)
                    else:
                        acc = arith.mulf(b, post[o], xf[k], float32)
                    for i in range(int(problem.mhc), HC):
                        acc = nvvm.fma(b, comb[i * HC + o], rf[i][k], acc, nvvm.FPRoundingMode.RN, float32)
                    accs.append(acc)
                pk[o][q] = bf16x2(b, accs[1], accs[0])
    unpacked = [[bf16_halves(b, pk[o][q]) for q in range(4)] for o in range(HC)]
    mixf = lambda o, c: unpacked[o][c // 2][c % 2]
    if aux:                              # mean over the streams of the rounded post-mix: (((0 + m0) + m1) + m2) + m3, times 1 / 4, rounded
        aw = []
        for q in range(4):
            lh = []
            for k in (0, 1):
                mean = f(0.0)
                for o in range(HC):
                    mean = arith.addf(b, mean, unpacked[o][q][k], float32)
                lh.append(arith.mulf(b, mean, f(0.25), float32))
            aw.append(bf16x2(b, lh[1], lh[0]))
        aw_vec = vector.from_elements(b, aw, int32x4)
        aux_at = at(AUX, H * 2, 16)
        b.st(aw_vec, aux_at, int32x4, alignment=16)
    # ---- hc_head, first pass: partial sum of squares and partial dot products with the 4 rows of fn
    ss = f(0.0)
    mx = [f(0.0)] * HC
    for o in range(HC):
        for c in range(8):
            x = mixf(o, c)
            ss = nvvm.fma(b, x, x, ss, nvvm.FPRoundingMode.RN, float32)
            mx = [nvvm.fma(b, fnr[o][m][c], x, mx[m], nvvm.FPRoundingMode.RN, float32) for m in range(HC)]
        if o + depth < HC:
            fnr[o + depth] = load_fn(o + depth)
    tot = _block_sum(b, [ss] + mx, smem, warp, lane, nw, 0)
    # ---- the scalar math of _hc_head_kernel: rsqrt = 1 / (sqrt(sumsq / K) + eps); pre = sigmoid(mix * rsqrt * scale + base) + hc_eps
    def recip(d):
        if plan.full_div:
            return nvvm.divf(b, f(1.0), d, float32, full=True)
        return nvvm.divf(b, f(1.0), d, float32, rnd=nvvm.FPRoundingMode.RN)

    ssm = arith.mulf(b, tot[0], f(1.0 / K), float32)
    if problem.mhc:
        rs = nvvm.rsqrt(b, arith.addf(b, ssm, f(norm_eps), float32), float32)
    else:
        sq = nvvm.sqrt_approx(b, ssm, float32) if plan.approx_sqrt else nvvm.sqrt(b, ssm, nvvm.FPRoundingMode.RN, float32)
        sq_plus_norm_eps = arith.addf(b, sq, f(norm_eps), float32)
        rs = recip(sq_plus_norm_eps)
    pre = []
    for m in range(HC):
        tot_times_rs = arith.mulf(b, tot[1 + m], rs, float32)
        z = nvvm.fma(b, tot_times_rs, scale, bs[m], nvvm.FPRoundingMode.RN, float32)
        z_product = arith.mulf(b, z, f(-1.4426950408889634), float32)
        e = nvvm.ex2(b, z_product, float32)
        e_sum = arith.addf(b, e, f(1.0), float32)
        e_recip = recip(e_sum)
        pre.append(arith.addf(b, e_recip, f(hc_eps), float32))
    # ---- second pass: y[c] = sum_o pre[o] * mix[o][c] in stream order, rounded to bf16
    yw = []
    for q in range(4):
        lh = []
        for k in (0, 1):
            y = None
            for o in range(HC):
                value = unpacked[o][q][k]
                if problem.mhc and y is not None:
                    y = nvvm.fma(b, pre[o], value, y, nvvm.FPRoundingMode.RN, float32)
                else:
                    t = arith.mulf(b, pre[o], value, float32)
                    y = t if y is None else arith.addf(b, y, t, float32)
            lh.append(y)
        yw.append(bf16x2(b, lh[1], lh[0]))
    yf = [h for word in yw for h in bf16_halves(b, word)]
    # ---- rms_norm of the rounded y
    s2 = None
    for c in range(8):
        t = arith.mulf(b, yf[c], yf[c], float32)
        s2 = t if s2 is None else arith.addf(b, s2, t, float32)
    (tot2,) = _block_sum(b, [s2], smem, warp, lane, nw, plan.rms_offset)
    tot2_product = arith.mulf(b, tot2, f(1.0 / H), float32)
    rms_eps_sum = arith.addf(b, tot2_product, f(rms_eps), float32)
    r2 = nvvm.rsqrt(b, rms_eps_sum, float32)
    ow = []
    for q in range(4):
        wf = bf16_halves(b, ww[q])

        def compute_lh(k):
            yf_times_r2 = arith.mulf(b, yf[2 * q + k], r2, float32)
            return arith.mulf(b, yf_times_r2, wf[k], float32)

        lh = [compute_lh(k) for k in (0, 1)]
        ow.append(bf16x2(b, lh[1], lh[0]))
    ow_vec = vector.from_elements(b, ow, int32x4)
    out_at = at(OUT, H * 2, 16)
    b.st(ow_vec, out_at, int32x4, alignment=16)
    if pdl:
        nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)
    return b.func(name, max_threads=NT)


def gen_hc_tail(M, H=4096, aux=True, name="hc_tail", pdl=True, *, variant=None, **kw):
    """gpu.func text and (grid, block, smem). mHC uses FX input order followed by one output.
    Original HalOps parameters (all !llvm.ptr<1>): %R residual, %X x, %P post, %C comb, %FN fn, %SC scale, %BS base,
    %W norm weight, %O out, %A aux. H must be a multiple of 256 and at most 8192 (H / 8 threads, whole warps)."""
    plan = lower_hc_tail(HcTailProblem(M, H, aux, **kw), pdl, variant=variant)
    return name, _emit(plan, name), plan.grid, plan.block, plan.smem
