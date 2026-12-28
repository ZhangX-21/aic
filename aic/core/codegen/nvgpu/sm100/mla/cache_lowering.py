"""Physical plans and validation for SM100 MLA cache updates."""

from dataclasses import dataclass

from aic.problems.mla.kvprep import KvPrepProblem
from aic.problems.mla.meta import MetaProblem
from aic.problems.mla.store import StoreProblem
from aic.sched.nvgpu.sm100.mla.kvprep import schedule_kvprep
from aic.sched.nvgpu.sm100.mla.meta import schedule_window
from aic.sched.nvgpu.sm100.mla.store import schedule_store


@dataclass(frozen=True)
class KvPrepPlan:
    problem: KvPrepProblem
    grid: tuple
    block: tuple
    with_query: bool = False


def lower_kvprep(p, *, with_query=False):
    if (any(type(v) is not int for v in (p.tokens, p.stride, p.hidden, p.cache_stride))
            or type(p.parts) is not bool or type(p.loc64) is not bool
            or type(p.eps) is not float or not 1e-37 <= p.eps <= 1.0):
        raise ValueError("invalid decode parameters")
    warps = schedule_kvprep(p.tokens)
    if p.hidden < 0 or p.hidden % 16 or p.stride < p.hidden + 576 or p.stride % 16:
        raise ValueError("invalid aligned QKV row layout")
    if not p.parts and (p.cache_stride < 656 or p.cache_stride % 16):
        raise ValueError("expected 16-byte aligned cache rows")
    if type(with_query) is not bool:
        raise ValueError("invalid query flag")
    if with_query and (p.parts or p.hidden != 1024 or p.stride != 1600):
        raise ValueError("query rotation requires fixed local decode rows")
    # A second CTA rotates the query independently of KV normalization and scatter.
    return KvPrepPlan(p, (p.tokens, 2 if with_query else 1, 1), (32 * warps, 1, 1), with_query)


@dataclass(frozen=True)
class MetaPlan:
    blocks: int
    threads: int
    variant: tuple = ()


def lower_meta(p: MetaProblem, *, mapped=False, ragged=False):
    if type(mapped) is not bool or type(ragged) is not bool or (ragged and not mapped):
        raise ValueError("ragged windows require a row mapping")
    if (any(type(v) is not int or not 0 <= v < 2**31 for v in (p.rows, p.lengths, p.window, p.page))
            or not 1 <= p.window <= 128 or not p.page or p.page & (p.page - 1) or p.rows * 128 >= 2**31):
        raise ValueError("invalid window or page")
    threads = schedule_window(p.window)
    return MetaPlan(max(p.rows, -(-p.lengths // threads), 1), threads, (p.window, p.page, mapped, ragged))


def lower_expand(n):
    if type(n) is not int or not 0 <= n < 2**31 - 32:
        raise ValueError("invalid batch")
    return MetaPlan(n, 32)


@dataclass(frozen=True)
class StorePlan:
    problem: StoreProblem
    grid: tuple
    block: tuple


def lower_store(problem, *, scatter_only=False):
    p = problem
    if (any(type(x) is not int for x in (p.tokens, p.rope_stride, p.cache_stride))
            or type(p.loc64) is not bool or type(scatter_only) is not bool
            or not 1 <= p.tokens <= 8 or max(p.rope_stride, p.cache_stride) >= 2**31 or p.rope_stride < 64 or p.rope_stride % 2
            or p.cache_stride < 656 or p.cache_stride % 16):
        raise ValueError("invalid MLA row layout")
    groups, threads = schedule_store(p.tokens, scatter_only, loc64=p.loc64)
    return StorePlan(p, (p.tokens, groups, 1), (threads, 1, 1))
