"""Physical plans and validation for SM100 mHC and HC tail."""

from collections.abc import Mapping
from dataclasses import dataclass

from aic.problems.mhc.ar import MhcProblem
from aic.problems.mhc.tail import HcTailProblem
from aic.core.errors import PolyUnsupported
from aic.sched.nvgpu.sm100.mhc.tail import HcTailSchedule, hc_tail_schedule, supports_tail_shape
from aic.sched.nvgpu.sm100.mhc.ar import CLUSTER, COLS, MhcSchedule, supports_mhc


@dataclass(frozen=True)
class HcTailPlan:
    problem: HcTailProblem
    schedule: HcTailSchedule
    grid: tuple
    block: tuple
    smem: int
    approx_sqrt: bool
    full_div: bool
    # Each warp owns 32 bytes. Five fp32 partials precede the RMS partial.
    rms_offset: int = 20


def lower_hc_tail(problem, pdl=True, *, variant=None):
    if any(type(flag) is not bool for flag in (problem.mhc, problem.aux, problem.with_post, pdl)):
        raise PolyUnsupported("invalid HC tail flags")
    if (problem.mhc and problem.aux) or (not problem.mhc and not problem.with_post):
        raise PolyUnsupported("invalid HC tail input or output contract")
    m, h = problem.M, problem.H
    if not supports_tail_shape(m, h):
        raise PolyUnsupported(f"hc_tail requires M in [1,16], H in [256,8192] divisible by 256, got M={m} H={h}")
    if variant is None:
        variant = {}
    if not isinstance(variant, Mapping) or variant.keys() - {"sqrt", "div", "sigmoid_ex2"}:
        raise PolyUnsupported("invalid HC tail math options")
    # The mHC path uses rsqrt directly. Both variants implement sigmoid with ex2 only.
    if problem.mhc and "sqrt" in variant:
        raise PolyUnsupported("mHC tail does not use a separate sqrt")
    if variant.get("sigmoid_ex2", True) is not True:
        raise PolyUnsupported("HC tail requires sigmoid_ex2=True")
    sqrt, div = variant.get("sqrt", "approx"), variant.get("div", "full")
    if sqrt not in ("approx", "rn") or div not in ("full", "rn"):
        raise PolyUnsupported("HC tail requires sqrt=approx|rn and div=full|rn")
    schedule = hc_tail_schedule(h, pdl)
    warps = schedule.threads // 32
    return HcTailPlan(problem, schedule, (m, 1, 1), (schedule.threads, 1, 1), 32 * warps if warps > 1 else 0,
                      approx_sqrt=not problem.mhc and sqrt == "approx", full_div=div == "full")


@dataclass(frozen=True)
class MhcPlan:
    problem: MhcProblem
    schedule: MhcSchedule
    quant: bool
    pdl: bool
    max_registers: int
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    tensors: int

    @property
    def name(self):
        return "mhc_step2c" if self.quant else "mhc_step2b"


def lower_mhc(problem, schedule: MhcSchedule, *, quant=True, pdl=True, max_registers=0):
    if (type(quant) is not bool or type(pdl) is not bool or type(max_registers) is not int
            or not 0 <= max_registers <= 255):
        raise PolyUnsupported("invalid mHC launch options")
    if not supports_mhc(problem) or not isinstance(schedule, MhcSchedule) or type(schedule.extra_warp) is not bool:
        raise PolyUnsupported("unsupported mHC launch geometry")
    exchange = problem.world > 0
    if schedule.extra_warp != (exchange or problem.comb_logits or not problem.return_logits):
        raise PolyUnsupported("mHC warp mapping does not cover exchange or Sinkhorn")
    return MhcPlan(problem, schedule, quant, pdl, max_registers, (CLUSTER, problem.tokens, 1),
                   (COLS + 32 * schedule.extra_warp, 1, 1), (14 if quant else 10) + int(exchange))
