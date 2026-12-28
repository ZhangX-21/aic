import pytest

from aic.problems.mla.rms512 import Rms512Problem
from aic.core.codegen.nvgpu.sm100.mla.decode_lowering import lower_rms512


@pytest.mark.parametrize("rows", range(1, 9))
def test_decode_coverage(rows):
    for warps in (1, 2, 4, 8):
        if rows % warps == 0:
            plan = lower_rms512(Rms512Problem(rows, 1600, 1e-6), warps)
            assert plan.blocks * plan.threads == 32 * rows


@pytest.mark.parametrize("rows,stride,warps", [
    (0, 512, 1), (9, 512, 1), (2, 496, 1), (2, 520, 1), (3, 1600, 2),
    (1, 2**31, 1), (True, 512, 1), (6, 512, 3), (2, 512, True),
])
def test_invalid_geometry(rows, stride, warps):
    with pytest.raises(ValueError):
        lower_rms512(Rms512Problem(rows, stride, 1e-6), warps)


@pytest.mark.parametrize("eps", [0., -1., float("inf"), float("nan"), 1e-80])
def test_invalid_epsilon(eps):
    with pytest.raises(ValueError):
        lower_rms512(Rms512Problem(2, 1600, eps))
