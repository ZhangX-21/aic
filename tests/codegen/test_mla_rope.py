import pytest

from aic.problems.mla.rope import Rope64Problem
from aic.core.codegen.nvgpu.sm100.mla.decode_lowering import lower_rope64


@pytest.mark.parametrize("m", [1, 5, 6, 8])
def test_tail(m):
    plan = lower_rope64(Rope64Problem(m, 16, 1, 4096, 256, 1600, 64))
    assert (plan.grid[0] - 1) * 128 < m * 17 * 8 <= plan.grid[0] * 128


def test_bad_stride():
    with pytest.raises(ValueError):
        lower_rope64(Rope64Problem(6, 16, 1, 4096, 256, 1599, 64))


@pytest.mark.parametrize("threads", [32, 64, 128, 256])
def test_grid(threads):
    plan = lower_rope64(Rope64Problem(7, 16, 1, 1024, 64, 64, 64), threads)
    assert plan.block == (threads, 1, 1)
    assert plan.grid == ((7 * 17 * 8 + threads - 1) // threads, 1, 1)


@pytest.mark.parametrize("row, head", [(1023, 64), (1024, 72), (4096, 0), (4096, 65)])
def test_bad_query(row, head):
    with pytest.raises(ValueError):
        lower_rope64(Rope64Problem(1, 16, 1, row, head, 64, 64))
