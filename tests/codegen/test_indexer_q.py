from dataclasses import replace

import pytest

from aic.problems.mla.indexer_q import IndexerQProblem
from aic.core.codegen.nvgpu.sm100.mla.indexer_lowering import lower_indexer_q


@pytest.mark.parametrize("warps", [1, 2, 4, 8])
def test_grid(warps):
    for m in range(1, 9):
        plan = lower_indexer_q(IndexerQProblem(m, 64, 192, 0.125), warps)
        assert plan.blocks * plan.threads == m * 64 * 32


@pytest.mark.parametrize("changes", [dict(tokens=0), dict(tokens=9), dict(heads=63), dict(stride=32),
                                     dict(stride=2**31), dict(scale=float("nan")), dict(scale=0.0)])
def test_invalid(changes):
    with pytest.raises(ValueError):
        lower_indexer_q(replace(IndexerQProblem(1, 64, 192, 0.125), **changes))
