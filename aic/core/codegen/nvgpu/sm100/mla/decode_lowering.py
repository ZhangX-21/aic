"""Physical plans and validation for SM100 MLA decode."""

from dataclasses import dataclass

from aic.problems.mla.rope import Rope64Problem
from aic.problems.mla.norm_quant import NormQuantProblem
from aic.problems.mla.rms512 import Rms512Problem
from aic.problems.mla.sigmoid_gate_quant import GateQuantProblem
from aic.sched.nvgpu.sm100.mla.norm_quant import norm_quant_schedule
from aic.sched.nvgpu.sm100.mla.rms512 import rms_load_words


@dataclass(frozen=True)
class Rope64Plan:
    problem: Rope64Problem
    grid: tuple
    block: tuple


def lower_rope64(problem, threads=128):
    p = problem
    if (any(type(v) is not int for v in (p.M, p.QH, p.KH, threads))
            or not 1 <= p.M <= 8 or (p.QH, p.KH) != (16, 1) or threads not in (32, 64, 128, 256)):
        raise ValueError("expected 1..8 tokens, 16 query heads and one key head")
    for heads, row, head in ((p.QH, p.QS, p.QHS), (p.KH, p.KS, p.KHS)):
        if (any(type(s) is not int or not 64 <= s < 2**31 or s % 8 for s in (row, head))
                or row < (heads - 1) * head + 64):
            raise ValueError("expected disjoint rows with aligned head and token strides")
    workers = p.M * (p.QH + p.KH)
    return Rope64Plan(p, (-(-workers * 8 // threads), 1, 1), (threads, 1, 1))


def lower_query_rope(tokens):
    """One block per token. The first eight lanes also rotate the latent key."""
    problem = Rope64Problem(tokens, 16, 1, 4096, 256, 1600, 64)
    plan = lower_rope64(problem, threads=problem.QH * 8)
    return Rope64Plan(problem, (tokens, 1, 1), plan.block)


@dataclass(frozen=True)
class NormQuantPlan:
    problem: NormQuantProblem
    grid: tuple
    block: tuple
    trigger_after_load: bool


def lower_norm_quant(problem, warps=None):
    warps, trigger = norm_quant_schedule(problem.rows, warps)
    if (any(type(i) is not int for i in (problem.rows, problem.width, problem.stride, warps))
            or problem.rows > 8 or problem.stride >= 2**31 or type(problem.eps) is not float
            or not 1.175494351e-38 <= problem.eps <= 3.40282346e38):
        raise ValueError("invalid MLA decode dimensions or epsilon")
    if problem.width != 1024 or problem.stride < problem.width or problem.stride % 8:
        raise ValueError("unsupported norm_quant width or row alignment")
    if problem.rows <= 0 or warps not in (1, 2, 4, 8) or problem.rows % warps:
        raise ValueError("expected whole warp groups")
    return NormQuantPlan(problem, (problem.rows // warps, 1, 1), (32 * warps, 1, 1), trigger)


@dataclass(frozen=True)
class Rms512Plan:
    problem: Rms512Problem
    blocks: int
    threads: int
    load_words: int


def lower_rms512(problem, warps=1):
    if (type(problem.rows) is not int or not 1 <= problem.rows <= 8
            or type(problem.stride) is not int or not 512 <= problem.stride < 2**31 or problem.stride % 16
            or type(problem.eps) is not float or not 1.175494351e-38 <= problem.eps <= 3.40282346e38):
        raise ValueError("invalid RMSNorm512 decode geometry or epsilon")
    if type(warps) is not int or warps not in (1, 2, 4, 8) or problem.rows % warps:
        raise ValueError("expected whole warp groups")
    return Rms512Plan(problem, problem.rows // warps, 32 * warps, rms_load_words(problem.rows))


@dataclass(frozen=True)
class GateQuantPlan:
    problem: GateQuantProblem
    grid: tuple
    block: tuple


def lower_sigmoid_gate_quant(p: GateQuantProblem, threads=128) -> GateQuantPlan:
    if (any(type(v) is not int for v in (p.rows, p.width, p.xs, p.gs, threads))
            or not 1 <= p.rows <= 8 or p.width != 4096 or max(p.xs, p.gs) >= 2**31
            or min(p.xs, p.gs) < p.width or p.xs % 8 or p.gs % 8
            or threads not in (32, 64, 128, 256)):
        raise ValueError("unsupported sigmoid_gate_quant layout or launch geometry")
    return GateQuantPlan(p, (p.rows * (p.width // 8) // threads, 1, 1), (threads, 1, 1))
