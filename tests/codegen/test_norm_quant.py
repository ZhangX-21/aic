import pytest

from aic.problems.mla.norm_quant import NormQuantProblem
from aic.core.codegen.nvgpu.sm100.mla.decode_lowering import lower_norm_quant


@pytest.mark.parametrize("rows,warps", [(1, 1), (4, 4), (6, 2), (8, 8)])
def test_coverage(rows, warps):
    plan = lower_norm_quant(NormQuantProblem(rows, 1024, 1600, 1e-6), warps)
    assert plan.grid[0] * plan.block[0] == rows * 32


@pytest.mark.parametrize("rows,stride", [(0, 1600), (3, 1600), (4, 1599), (2, 16)])
def test_invalid(rows, stride):
    with pytest.raises(ValueError):
        lower_norm_quant(NormQuantProblem(rows, 1024, stride, 1e-6), 2)


@pytest.mark.parametrize("eps", [0., -1., float("nan"), float("inf"), 1e-80])
def test_epsilon(eps):
    with pytest.raises(ValueError):
        lower_norm_quant(NormQuantProblem(6, 1024, 1600, eps))


@pytest.mark.parametrize("rows,width,stride,warps", [
    (9, 1024, 1600, 1), (1, 512, 1600, 1), (2, 1024, 2**31, 2),
    (3, 1024, 1600, 3), (True, 1024, 1600, 1), (4, 1024, 1600, True),
])
def test_geometry(rows, width, stride, warps):
    with pytest.raises(ValueError):
        lower_norm_quant(NormQuantProblem(rows, width, stride, 1e-6), warps)


@pytest.mark.parametrize("rows", range(1, 9))
def test_default(rows):
    plan = lower_norm_quant(NormQuantProblem(rows, 1024, 1600, 1e-6))
    assert plan.grid[0] * plan.block[0] == rows * 32
