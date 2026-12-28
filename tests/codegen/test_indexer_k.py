import pytest

from aic.problems.mla.indexer_k import IndexerKProblem
from aic.core.codegen.nvgpu.sm100.mla.indexer_lowering import lower_indexer_k


@pytest.mark.parametrize("warps", [1, 2, 4, 8])
def test_grid(warps):
    for m in range(1, 9):
        plan = lower_indexer_k(IndexerKProblem(m, 192, 64, 1e-6), warps)
        assert (plan.blocks - 1) * warps < m <= plan.blocks * warps
        assert plan.threads == warps * 32
        assert plan.tail == bool(m % warps)


@pytest.mark.parametrize("args", [(0, 128, 64, 1e-6), (9, 128, 64, 1e-6), (1, 130, 64, 1e-6),
                                  (1, 192, 63, 1e-6), (1, 192, 64, float("nan"))])
def test_invalid(args):
    with pytest.raises(ValueError):
        lower_indexer_k(IndexerKProblem(*args))
