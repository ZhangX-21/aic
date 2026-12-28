import pytest

from aic.problems.mla.bmm import MlaBmmProblem
from aic.core.codegen.nvgpu.sm100.mla.bmm_lowering import lower_kc


@pytest.mark.parametrize("nc", [32, 64])
@pytest.mark.parametrize("t", [1, 6, 8])
def test_rotation_coverage(nc, t):
    p = MlaBmmProblem(t, 16, 192, 512, 256)
    plan = lower_kc(p, nc, rope=True)
    assert plan.rope and plan != lower_kc(p, nc)
    assert plan.block[0] >= 8 * t
    # Each head launches a dedicated CTA for its rotary suffix.
    assert plan.grid == (512 // nc + 1, 16, 1)
    assert plan.rotary_vectors == 8
    assert lower_kc(p, nc).grid == (512 // nc, 16, 1)
    with pytest.raises(ValueError):
        lower_kc(MlaBmmProblem(t, 16, 192, 512, 192), nc, rope=True)
