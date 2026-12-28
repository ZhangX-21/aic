import pytest

from aic.problems.hca.qprep import QPrepProblem
from aic.core.codegen.nvgpu.sm100.hca.input_lowering import lower_qprep


@pytest.mark.parametrize("warps", [1, 2, 4])
def test_rows(warps):
    plan = lower_qprep(QPrepProblem(1e-6), warps)
    assert plan.grid[0] * plan.block[0] == 128


def test_invalid():
    with pytest.raises(ValueError):
        lower_qprep(QPrepProblem(1e-6), 3)


@pytest.mark.parametrize("problem", [
    QPrepProblem(1e-5), QPrepProblem(heads=8), QPrepProblem(width=256), QPrepProblem(rotary=128),
])
def test_invalid_layout(problem):
    with pytest.raises(ValueError):
        lower_qprep(problem)
