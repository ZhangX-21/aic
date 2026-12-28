import pytest

from aic.problems.mla.wk_proj import WkProblem
from aic.core.codegen.nvgpu.sm100.projection.lowering import lower_wk_proj


@pytest.mark.parametrize("m", [1, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("stages", [8, 16])
def test_wk_geometry(m, stages):
    plan = lower_wk_proj(WkProblem(m, 192, 4096, 4104), stages)
    assert plan.grid == (48, 1, 1)
    assert plan.block == (32, 1, 1)
    assert plan.cluster == (4, 1, 1)
    assert plan.smem == stages * 2304 + 512


@pytest.mark.parametrize("args", [
    (0, 192, 4096, 4096), (2, 192, 4096, 4096), (9, 192, 4096, 4096),
    (3, 176, 4096, 4096), (3, 192, 2048, 4096), (3, 192, 4096, 4088),
    (3, 192, 4096, 4097), (3, 192, 4096, 2**31),
])
def test_wk_reject(args):
    with pytest.raises(ValueError):
        lower_wk_proj(WkProblem(*args))


@pytest.mark.parametrize("stages", [8, 16])
def test_wk_registry(monkeypatch, stages):
    from aic.core.implementations import implementations
    from aic.targets.nvgpu.sm100 import wk_proj
    from aic.targets.nvgpu.common.contracts import projection_problem

    problem = projection_problem("wk", 3, 192, 4096, stride=4104)
    monkeypatch.setattr(wk_proj, "load_kernels", lambda text: text)
    monkeypatch.setattr(wk_proj, "Launcher", lambda *args, pdl: (*args, pdl))
    options = dict(backend="nvgpu", route="kernel", exact=True, stages=stages)
    assert implementations.bind("wk_proj", problem=object(), **options) is None
    with pytest.raises(ValueError):
        implementations.bind("wk_proj", problem=WkProblem(2, 192, 4096, 4096), **options)
    bound = implementations.bind("wk_proj", problem=problem, **options)
    plan = lower_wk_proj(problem, stages)
    name, text = wk_proj.gen_wk_kernel(plan)
    assert bound == (text, name, plan.grid, plan.block, plan.smem, 3, True)
