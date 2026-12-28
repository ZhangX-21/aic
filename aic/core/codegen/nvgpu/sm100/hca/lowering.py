"""Physical plans and validation for SM100 HCA."""

from dataclasses import dataclass
from types import MappingProxyType

from aic.problems.hca.combine import HcaCombineProblem
from aic.problems.hca.core import CoreProblem
from aic.problems.hca.postmix import HcaPostmixProblem
from aic.problems.hca.qk import QkProblem
from aic.sched.nvgpu.sm100.hca.combine import combine_schedule, serial_reduction
from aic.sched.nvgpu.sm100.hca.core import validate_partial_mode
from aic.sched.nvgpu.sm100.hca.postmix import postmix_schedule
from aic.sched.nvgpu.sm100.hca.qk import qk_schedule


@dataclass(frozen=True)
class CombinePlan:
    blocks: int
    one_row: bool
    one_vector: bool
    serial: bool
    threads: int = 128


def lower_combine(p: HcaCombineProblem, counters, slot_bytes, specialize=True, *, gluon_version=None):
    if type(specialize) is not bool:
        raise ValueError("expected a boolean combine specialization flag")
    if any(type(v) is not int for v in (p.ranks, p.tiles, p.tokens, p.tokens_per_request, p.ratio, counters, slot_bytes)):
        raise ValueError("expected integer HCA combine dimensions")
    if p.ranks != 4 or not 1 <= p.tiles <= 32 or min(p.tokens, p.tokens_per_request, p.ratio) <= 0:
        raise ValueError("unsupported HCA combine shape")
    if not 0 < counters < (1 << 20) or slot_bytes % 16 or slot_bytes < p.tokens * 16 * 512 * 2:
        raise ValueError("invalid push capacity or epoch size")
    # Grid must cover every counter even when some blocks have no rows.
    return CombinePlan(counters, *combine_schedule(p, counters, specialize, gluon_version))


def lower_partial(p: CoreProblem, *, gluon_version=None, serial=None):
    kp, ep, ne = p.layout
    for pages, stride, size in ((p.window_pages, p.window_stride, kp),
                                (p.extra_pages, p.extra_stride, ep)):
        if type(pages) is not int or type(stride) is not int or pages < 1 or stride < size * 584 or stride % 16 or pages * stride >= 2**31:
            raise ValueError("unsupported V4 cache layout")
    if serial is not None and type(serial) is not bool:
        raise ValueError("expected a boolean reduction order flag")
    if serial is None:
        serial = serial_reduction(p.tiles, gluon_version)
    cfg = dict(NT=p.tiles, KT=2, NK=128, NE=ne, IS=128, EIS=ne, KP=kp, EP=ep,
                KP_SHIFT=kp.bit_length() - 1, EP_SHIFT=ep.bit_length() - 1, KS=p.window_stride, ES=p.extra_stride,
                KTOKENS=p.window_pages * kp, ETOKENS=p.extra_pages * ep,
                KP_SCALE_OFF=kp * 576, EP_SCALE_OFF=ep * 576, KV_ROW=576,
                KV_SROW=8, SCALE=p.scale, QS=16 * 512, SERIAL_Q=serial)
    return MappingProxyType(cfg)


def lower_core(p: CoreProblem, blocks, slot_bytes):
    if p.tiles != 18:
        raise ValueError("unsupported persistent HCA geometry")
    partial = lower_partial(p)
    if blocks < 6 * 18:
        raise ValueError("grid cannot cover all partial tiles")
    plan = lower_combine(HcaCombineProblem(6, 18, 4, 6, 128), blocks, slot_bytes)
    combine = dict(PLAN=plan, NT=18, T=6, NL=16, D=512, W=4, C_RATIO=128, TPR=6, NPROG=blocks)
    return partial, MappingProxyType(combine)


def lower_late_core(problem, blocks, slot_bytes, sms):
    """Leave one SM per side-stream block even at one CTA per SM."""
    if blocks + 6 > sms:
        raise ValueError("insufficient room for late tile producers")
    partial, combine = lower_core(problem, blocks, slot_bytes)

    mix = HcaPostmixProblem(6, 8, True)
    plan = lower_postmix(mix, blocks)
    if not plan.padding_blocks or plan.grid > blocks:
        raise ValueError("insufficient postmix grid")
    return (MappingProxyType(dict(partial, TPR=6, C_RATIO=128)),
            MappingProxyType(dict(combine, MIX_PLAN=plan)))


def lower_standalone(problem, mode, schedule, *, metadata_ready=False):
    validate_partial_mode(mode, problem.tiles, metadata_ready)
    if type(schedule.tiles_per_token) is not int or type(schedule.serial) is not bool:
        raise ValueError("invalid HCA partial schedule")
    early = problem.tiles == 19 and mode == 2
    cfg = dict(lower_partial(problem, serial=schedule.serial))
    if schedule.tiles_per_token != (1 if mode == 2 else cfg["NT"]):
        raise ValueError("partial grid does not cover the selected tiles")
    cfg.update(STANDALONE=True, READY_LATE=early, PIPELINE_FIRST=mode == 1 and problem.tiles == 19)
    if mode:
        cfg.update(TPR=6, C_RATIO=128)
    if mode == 1:
        cfg.update(TILE1=True)
    return MappingProxyType(cfg), (6, schedule.tiles_per_token, 1)


def lower_persistent(problem, blocks, slot_bytes, sms, late, producers):
    if any(type(v) is not int for v in (blocks, slot_bytes, sms, producers)) or type(late) is not bool:
        raise ValueError("invalid persistent HCA options")
    if blocks > sms:
        raise ValueError("persistent grid exceeds resident SM count")
    if producers != (6 if late else 0):
        raise ValueError("invalid late producer coverage")
    if late:
        return (*lower_late_core(problem, blocks, slot_bytes, sms), (producers, 1, 1))
    return (*lower_core(problem, blocks, slot_bytes), None)


@dataclass(frozen=True)
class QkPlan:
    problem: QkProblem
    shared_bytes: int
    threads: int
    query_offset: int
    barrier_offset: int
    atoms: int


def lower_qk(problem):
    if any(type(dim) is not int for dim in (problem.keys, problem.heads, problem.width)):
        raise ValueError("expected static integer tile dimensions")
    warps, atom = qk_schedule(problem)
    if (problem.width % atom or atom * 2 != 128 or warps * 16 != problem.keys
            or (problem.keys + problem.heads) // 16 > 8):
        raise ValueError("incompatible QK swizzle or async copy groups")
    query = problem.keys * problem.width * 2
    barrier = query + problem.heads * problem.width * 2
    return QkPlan(problem, barrier + 64 + 1024, warps * 32, query, barrier, problem.width // atom)


@dataclass(frozen=True)
class HcaPostmixPlan:
    problem: HcaPostmixProblem
    grid: int
    single_item: bool
    codes: tuple
    scales: tuple
    padding_blocks: int
    stagger: bool = False


def lower_postmix(p: HcaPostmixProblem, sms, grid=None):
    blocks, extra, stagger = postmix_schedule(p, sms, grid)
    items = p.tokens * 4
    width = (64 // p.groups) * 512
    rows = p.groups * p.tokens
    leading = (p.groups, p.tokens) if p.group_major else (p.tokens, p.groups)
    padded = (rows + 127) // 128 * 128
    if extra and (blocks != items or extra * 512 < (padded - rows) * (width // 32)):
        raise ValueError("incomplete HCA Postmix scale coverage")
    return HcaPostmixPlan(p, blocks + extra, blocks == items, (*leading, width),
                          (padded, width // 32), extra, stagger)
