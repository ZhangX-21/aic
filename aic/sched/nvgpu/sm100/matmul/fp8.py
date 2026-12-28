"""Select the implementation, tile and worker count of an SM100 FP8 product."""
import math
from dataclasses import dataclass
from pathlib import Path

from aic.core.errors import PolyUnsupported
from aic.sched.ir import Program, fp8_gemm_mma, fp8_gemm_tcgen05
from aic.sched.nvgpu.target import B200
from aic.sched.state import checked_ops
from aic.sched.strategy import TilingMode, manual_override, selector

from . import fp8_cost


def select_fp8_gemm(M, N, K, sms=B200.sms):
    """(bn, stages, cta_group) of the sm_100 FP8 GEMM (sched.fp8_gemm_tcgen05).
    Default: fp8_cost.select_fp8_gemm. isl counts the tiles, the padded work and the traffic of every kernel for this shape and a fitted
    efficiency per kernel ranks them (the persistent CTA pair, TMA, 256 x 256 tile: 3139 TFLOP/s at 8192^3 on B200; one CTA with
    cp.async: 2569 for bn=256, 1843 for bn=128). AIC_SELECT=heuristic uses the rule below instead: the pair kernel when M and N are
    multiples of 256, otherwise the wide tile unless the narrow one fills the SMs and the wide one does not."""
    heuristic = selector(TilingMode.ISL) == TilingMode.HEURISTIC
    if (M % 128 or K % 128 or N % 32) and (heuristic or not fp8_cost.mma_valid(M, N, K)):
        return None
    if not heuristic:
        pick = fp8_cost.select_fp8_gemm(M, N, K)
        return None if pick is None else pick[:3]
    if N % 128:
        return (64 if N % 64 == 0 else 32), 8, 1
    if M % 256 == 0 and N % 256 == 0:
        return 256, 4, 2
    rate = {256: 1.0, 128: 0.72}
    best = None
    for bn, stages in ((256, 4), (128, 6)):
        if N % bn:
            continue
        blocks = (M // 128) * (N // bn)
        eff = blocks / (math.ceil(blocks / sms) * sms)
        score = rate[bn] * eff
        if best is None or score > best[0] * 1.001:
            best = (score, bn, stages)
    return None if best is None else (best[1], best[2], 1)


def choose_pairs(M, N, K, BN=256, max_pairs=B200.sms // 2):
    return fp8_cost.pair_count((M // 256) * (-(-N // BN)), max_pairs, BN)


def fp8_schedule(info, sms):
    M, N, K = info["M"], info["N"], info["K"]
    if min(M, N, K, sms) <= 0:
        raise PolyUnsupported("FP8 requires a nonempty product and device")
    env = manual_override("AIC_FP8_SCHED")
    if env:
        schedule = Program.from_text(Path(env).read_text())
    else:
        if info["scales"] == "block":      # block scaled pair kernels only (M % 256, N % 128, K % 512), chosen by the isl ranking
            pick = fp8_cost.select_fp8_block(M, N, K)
            pick = pick[:3] if pick else None
        else:
            pick = select_fp8_gemm(M, N, K, sms)
        if pick is None:
            raise PolyUnsupported("fp8 gemm: the block scaled kernel needs M % 256 == 0, N % 128 == 0, K % 512 == 0" if info["scales"] == "block"
                                  else f"fp8 gemm: M and K must be multiples of 128 and N a multiple of 32, got {M}x{N}x{K}")
        if pick[2] == 0:        # the legacy tensor core kernel for tiny shapes (fp8_cost.MMA_KEY)
            # For long unrolled reductions with few warps, halve the
            # fragment load count and expose twice as many independent tiles.
            schedule = fp8_gemm_mma(wide_loads=K == 512 and M * N <= 32768)
        else:
            schedule = fp8_gemm_tcgen05(*pick)

    selected = decode_fp8(schedule)
    pairs = None
    if selected.cta_group == 2:
        if sms < 2 or M < 256:
            raise PolyUnsupported("FP8 CTA pairs require two SMs and a complete M tile")
        pairs = choose_pairs(M, N, K, selected.tile[1], sms // 2)
    elif info["scales"] == "block":
        raise PolyUnsupported("block scales require CTA pairs")
    return selected, pairs


@dataclass(frozen=True)
class Fp8Schedule:
    program: Program
    tile: tuple[int, int, int]
    cta_group: int
    stages: int


_MMA = "mma.sync.m16n8k32.e4m3"
_SINGLE = "tcgen05.mma.cta_group1.f8f6f4"
_PAIR = "tcgen05.mma.cta_group2.f8f6f4"
_TC_OPS = ({"promote.A", "promote.B"}, set())


def decode_fp8(program):
    ops = checked_ops(program, {_MMA: (set(), set()), _SINGLE: _TC_OPS, _PAIR: _TC_OPS})
    tile = tuple(ops["tile.block"]["sizes"])
    if len(tile) != 3 or len(ops["instr"]) != 1:
        raise PolyUnsupported("invalid FP8 tile or instruction options")
    group = {_MMA: 0, _SINGLE: 1, _PAIR: 2}[ops["instr"]["op"]]
    if ops["accumulate"] != {"operand": "C", "space": "tmem" if group else "register"}:
        raise PolyUnsupported("invalid FP8 accumulator")
    stages = 0
    if group:
        stages = ops["promote.A"]["stages"]
        for operand in "AB":
            promotion = ops["promote." + operand]
            if (promotion["copy"] != ("tma" if group == 2 else "cp.async") or
                    promotion["space"] != "shared" or promotion["vec"] != 16 or promotion["pad"]
                    or not promotion.get("swizzle") or promotion["stages"] != stages or stages < 2):
                raise PolyUnsupported("incompatible FP8 copy, swizzle or staging")
    return Fp8Schedule(program, tile, group, stages)
