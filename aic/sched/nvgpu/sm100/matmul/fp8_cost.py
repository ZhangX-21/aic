"""B200 calibration for SM100 FP8 GEMM."""

import math

from aic.sched.isl_select import _Op, analyze
from aic.sched.nvgpu.target import B200

# ---- FP8 GEMM on Blackwell (sm_100, B200) ---------------------------------------------------------------------------------
# The shared ISL analyzer derives the tile statistics (tiles per dimension, padded work, traffic from L2 for ragged shapes) for the iteration domain
# S[m,n,k] with A[m,k], B[n,k] (e4m3, 1 byte) and C[m,n] (bf16, 2 bytes); the kernels differ in the MMA tile (128 rows for one CTA, 256 rows
# for a CTA pair) and in how many tiles run at once (152 CTAs, or 76 persistent pairs). The efficiency of each kernel is a fitted constant.
# CALIBRATION (B200, 152 SMs). Each kernel has a fixed time T0 (launch, tensor memory, barriers, exit; the graph launch floor of about
# 1 us is included), a time Tw per wave of tiles (pipeline fill, last k-step, epilogue of a tile; it does not overlap when a unit has
# only one or two tiles) and a throughput efficiency E relative to PEAK_FP8_B200 for the work with the wave efficiency of the tile count:
# t = T0 + waves * Tw + padded_flops / (PEAK * E * wave_eff).
# (T0, E, Tw) of every kernel are least-squares fits (log time) to CUDA-graph timings of 63 shapes (47 for the pair kernel, 4 stages: 6 stages
# were 3 to 15% slower) (M 128..8192, N 128..8192, K 512..4096),
# so they are fits and not tests. E above 1 for the one CTA bn256 kernel means the fit moved part of the per-tile cost into Tw; the
# constants are only meaningful together. The ranking check in tests/eval_fp8_select.py compares picks against fresh measurements.
SMS_B200 = B200.sms
PEAK_FP8_B200 = 3400.0    # TFLOP/s: 152 SMs * 16384 FLOP/clk * 1.37 GHz, the clock the card holds under a tensor load (1163 W cap)
L2_BW_B200 = 20e12        # bytes/s delivered into the SMs by TMA / cp.async from L2 (about 67 B/clk/SM measured)
FP8_CONFIGS = {           # (cta_group, bn, stages): (E, Tw in microseconds, T0 in microseconds), see CALIBRATION
    (1, 32, 8): (0.168, 1.165, 0.957),
    (1, 64, 8): (0.328, 1.545, 0.942),
    (1, 128, 6): (0.544, 2.24, 0.782),
    (1, 256, 4): (1.121, 4.448, 0.367),
    (2, 256, 4): (1.247, 0.653, 4.667),
}


class _Fp8Stmt:
    """C[m,n] += A[m,k] * B[n,k] with iteration dims (m, n, k) = (0, 1, 2); B is [N,K]"""
    def __init__(self, M, N, K):
        self.ndim, self.bounds = 3, [M, N, K]
        self.ins, self.out = [_Op([0, 2]), _Op([1, 2])], _Op([0, 1])


def analyze_fp8(st, cta_group, bn):
    """isl counts for one kernel: tiles of (128 * cta_group) x bn x 128, bytes loaded per operand (1 byte per fp8 element) and written."""
    info = analyze(st, {"y": 0, "x": 1, "k": 2, "a": 0, "b": 1}, 128 * cta_group, bn, 128)
    info["traffic_bytes"] = info["A"]["loads"] + info["B"]["loads"] + 2 * info["C"]["elements"]
    info["bn"] = bn
    return info


def pair_count(total, max_pairs, bn=256):
    """pairs of the persistent kernel for `total` tiles: the smallest count that needs the fewest waves (4096^3: 256 tiles, 64 pairs run 4 full
    waves, 76 pairs run 3.4 waves rounded up to 4 and are 6% slower); a grid of at most max_pairs / 2 tiles of bn 256 uses 2 x tiles pairs, every
    tile split in two halves, so the machine is filled."""
    if bn == 256 and 2 * total <= max_pairs:
        return max_pairs
    best = None
    for p in range(1, min(max_pairs, total) + 1):
        waves = -(-total // p)
        if best is None or waves < best[0]:
            best = (waves, p)
    return best[1]


def predict_fp8(info, M, N, K, cta_group, eff):
    """predicted (TFLOP/s, seconds) of one kernel. A pair of CTAs is one work unit (pair_count of them run at once); one CTA is one unit, 152 at once."""
    slots = SMS_B200 // cta_group
    if cta_group == 2:
        slots = pair_count(info["blocks"], slots, info["bn"])
    waves = math.ceil(info["blocks"] / slots)
    wave_eff = info["blocks"] / (waves * slots)
    e, tw, t0 = eff
    t_comp = info["padded_flops"] / (PEAK_FP8_B200 * 1e12 * e * wave_eff)
    t = max(t_comp, info["traffic_bytes"] / L2_BW_B200) + (t0 + waves * tw) * 1e-6
    return 2.0 * M * N * K / t / 1e12, t


# Block scaled pair kernels (kind::mxf8f6f4.block_scale, one scale warp, one scale group per 4 k-blocks): (E, Tw, T0) fitted on 31 shapes (M % 256, N % 128,
# K % 512). BN 64 / 128 are correct but slower than 256 on every measured shape (the same shared memory limit 2 BN / (256 + BN) as without scaling, plus the
# scale warp, which cannot keep up with a group per 0.9 us); the selector keeps them so that a faster narrow kernel is picked up by the fit alone.
FP8_BLOCK_CONFIGS = {
    (2, 64, 4): (0.274, 0.045, 4.931),
    (2, 128, 4): (0.529, 0.0, 5.654),
    (2, 256, 4): (0.969, 0.761, 4.392),
}


def rank_fp8_block(M, N, K):
    """block scaled pair kernels ordered by predicted TFLOP/s: [(tflops, (cta_group, bn, stages), isl counts)]; needs M % 256, N % 128, K % 512"""
    if M % 256 or N % 128 or K % 512:
        return []
    st, out, cache = _Fp8Stmt(M, N, K), [], {}
    for (g, bn, stages), eff in FP8_BLOCK_CONFIGS.items():
        info = cache.setdefault((g, bn), analyze_fp8(st, g, bn))
        out.append((predict_fp8(info, M, N, K, g, eff)[0], (g, bn, stages), info))
    out.sort(key=lambda x: -x[0])
    return out


def select_fp8_block(M, N, K):
    """(bn, stages, cta_group, predicted TFLOP/s) of the best block scaled pair kernel, or None"""
    r = rank_fp8_block(M, N, K)
    if not r:
        return None
    t, (g, bn, stages), _ = r[0]
    return bn, stages, g, t


# The legacy tensor core kernel for tiny shapes (gpu_fp8_mma.py, mma.sync.m16n8k32 e4m3): no tensor memory, no barrier, one warp per 16 x 16 tile of C.
# t = T0 + K x cK + padded_flops / (PEAK x E), fitted on 48 shapes (M, N in 128..1024, K in 128..512, rms log error 0.07), against measured one CTA tcgen05
# timings it decides correctly on 48 of 48 (it wins for K <= 256 and M x N up to about 131072 to 262144; the tcgen05 kernels win from there).
MMA_T0, MMA_E, MMA_CK = 1.286, 0.0799, 2.70        # us, efficiency of PEAK_FP8_B200, ns per element of K
MMA_KEY = (0, 16, 0)                              # (cta_group, bn, stages) of the candidate: cta_group 0 = no tcgen05


def mma_valid(M, N, K):
    return M % 16 == 0 and N % 16 == 0 and K % 64 == 0 and K <= 512


def predict_mma(M, N, K):
    t = MMA_T0 * 1e-6 + MMA_CK * K * 1e-9 + 2.0 * M * N * K / (PEAK_FP8_B200 * 1e12 * MMA_E)
    return 2.0 * M * N * K / t / 1e12, t


def rank_fp8(M, N, K):
    """valid kernels ordered by predicted TFLOP/s: [(tflops, (cta_group, bn, stages), isl counts)]"""
    st, out, cache = _Fp8Stmt(M, N, K), [], {}
    if mma_valid(M, N, K):
        out.append((predict_mma(M, N, K)[0], MMA_KEY, {"blocks": (M // 16) * (N // 16), "ktiles": K // 32, "traffic_bytes": (M + N) * K + 2 * M * N}))
    for (g, bn, stages), eff in FP8_CONFIGS.items():
        if M % (128 * g) or N % (bn if g == 1 else 32) or K % 128:      # the pair kernel handles a partial last column of tiles (TMA zero fill)
            continue
        info = cache.setdefault((g, bn), analyze_fp8(st, g, bn))
        out.append((predict_fp8(info, M, N, K, g, eff)[0], (g, bn, stages), info))
    out.sort(key=lambda x: -x[0])
    return out


def select_fp8_gemm(M, N, K):
    """(bn, stages, cta_group, predicted TFLOP/s) of the best valid FP8 kernel, or None when no kernel fits the shape"""
    r = rank_fp8(M, N, K)
    if not r:
        return None
    t, (g, bn, stages), _ = r[0]
    return bn, stages, g, t
