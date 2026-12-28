"""Physical plans and validation for SM100 K and Q indexers."""

from dataclasses import dataclass

from aic.problems.mla.indexer_k import IndexerKProblem
from aic.problems.mla.indexer_q import IndexerQProblem
from aic.sched.nvgpu.sm100.mla.indexer_k import DEFAULT_WARPS, supports_indexer_k
from aic.sched.nvgpu.sm100.mla.indexer_q import indexer_q_warps


@dataclass(frozen=True)
class IndexerKPlan:
    problem: IndexerKProblem
    warps: int
    blocks: int
    tail: bool

    @property
    def threads(self):
        return 32 * self.warps


def lower_indexer_k(p: IndexerKProblem, warps=None):
    if not supports_indexer_k(p):
        raise ValueError("unsupported SM100 indexer K problem")
    rows = p.tokens
    if warps is None:
        warps = DEFAULT_WARPS
    if type(warps) is not int or warps not in (1, 2, 4, 8):
        raise ValueError("unsupported warp count")
    return IndexerKPlan(p, warps, -(-rows // warps), bool(rows % warps))


@dataclass(frozen=True)
class IndexerQPlan:
    problem: IndexerQProblem
    warps: int

    @property
    def threads(self):
        return self.warps * 32

    @property
    def blocks(self):
        return self.problem.tokens * self.problem.heads // self.warps


def lower_indexer_q(p, warps=None):
    if type(p.tokens) is not int or not 1 <= p.tokens <= 8 or type(p.heads) is not int or p.heads != 64:
        raise ValueError("expected 1..8 tokens and 64 heads")
    if type(p.stride) is not int or not p.heads <= p.stride <= (2**31 - 1) // p.tokens:
        raise ValueError("invalid gate stride")
    if type(p.scale) is not float or not 1e-37 <= p.scale <= 1.0:
        raise ValueError("invalid weight scale")
    if warps is None:
        warps = indexer_q_warps(p.tokens)
    if type(warps) is not int or warps not in (1, 2, 4, 8):
        raise ValueError("unsupported warp count")
    return IndexerQPlan(p, warps)
