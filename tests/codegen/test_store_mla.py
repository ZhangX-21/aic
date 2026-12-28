import pytest

from aic.problems.mla.store import StoreProblem
from aic.core.codegen.nvgpu.sm100.mla.cache_lowering import lower_store


@pytest.mark.parametrize("m,rs,cs", [(0, 64, 656), (9, 64, 656), (1, 65, 656), (1, 64, 640), (1, 64, 657)])
def test_bad_layout(m, rs, cs):
    with pytest.raises(ValueError):
        lower_store(StoreProblem(m, rs, cs, True))


def test_launch():
    p = StoreProblem(6, 1600, 672, False)
    assert lower_store(p).block == (128, 1, 1)
    assert lower_store(p, scatter_only=True).block == (164, 1, 1)


@pytest.mark.parametrize("rows", range(1, 9))
@pytest.mark.parametrize("wide", [False, True])
def test_scatter_layout(rows, wide):
    p = StoreProblem(rows, 64, 656, wide)
    plan = lower_store(p, scatter_only=True)
    assert plan.grid == (rows, 1, 1)
    assert plan.block == (32 if wide else 164, 1, 1)
