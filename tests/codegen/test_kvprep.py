import pytest

from aic.problems.mla.kvprep import KvPrepProblem
from aic.core.codegen.nvgpu.sm100.mla.cache_lowering import lower_kvprep


@pytest.mark.parametrize("stride,cache", [(1599, 656), (1584, 656), (1600, 655), (1600, 657)])
def test_invalid(stride, cache):
    with pytest.raises(ValueError):
        lower_kvprep(KvPrepProblem(6, stride, 1024, 1e-6, cache, True, False))


def test_parts():
    assert lower_kvprep(KvPrepProblem(6, 1600, 1024, 1e-6, 0, False, True)).grid == (6, 1, 1)


@pytest.mark.parametrize("parts,loc64", [(False, False), (False, True), (True, False)])
def test_standalone_binding_keeps_fusion_layout_guard(monkeypatch, parts, loc64):
    from aic.core.implementations import implementations
    from aic.targets.nvgpu.sm100.mla import stages
    from aic.targets.nvgpu.common.cache import cache_problem

    spec = KvPrepProblem(3, 1616, 1024, 1e-6, 0 if parts else 672, loc64, parts)
    matched = cache_problem("parts" if parts else "prep", spec)
    options = dict(backend="nvgpu", route="kernel", exact=True, problem=matched)
    monkeypatch.setattr(stages, "load_kernels", lambda text: text)
    monkeypatch.setattr(stages, "Launcher", lambda *args, pdl: (*args, pdl))
    with pytest.raises(ValueError):
        implementations.bind("mla_kvprep", **options)
    bound = implementations.bind("mla_kvprep_standalone", **options)
    plan = lower_kvprep(spec)
    name, text = stages.emit_kvprep(plan=plan)
    assert bound == (text, name, plan.grid, plan.block, stages.SMEM, 6, True)
