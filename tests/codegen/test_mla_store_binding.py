"""Compare registered cache launches with the expected kernel ABIs."""
import pytest

from aic.core.implementations import implementations
from aic.targets.nvgpu.sm100.mla import store_binding as backend
from aic.problems.mla.store import StoreProblem
from aic.core.codegen.nvgpu.sm100.mla.cache_lowering import lower_store


@pytest.fixture
def bind(monkeypatch):
    loaded = []
    modules = {}

    def load(text):
        loaded.append(text)
        return text

    monkeypatch.setattr(backend, "load_kernels", load)
    monkeypatch.setattr(backend, "Launcher", lambda *args, **kwargs: (args, kwargs))

    def bind_kernel(kind, **options):
        return implementations.bind(kind, backend="nvgpu", route="kernel", exact=True,
                                    device=0, modules=modules, **options)

    return bind_kernel, loaded


@pytest.mark.parametrize("loc64", [False, True])
def test_fused_store(bind, loc64):
    launch, loaded = bind
    for rows in (3, 6):
        plan = lower_store(StoreProblem(rows, 1600, 656, loc64))
        text = backend.emit_quant(plan, fused=True)
        assert launch("mla_cache_store", problem=plan.problem) == (
            (text, "mla_store", plan.grid, plan.block, 0, 4), {"scalars": (), "pdl": True})
    assert loaded == [text]


@pytest.mark.parametrize("rows", [1, 6])
def test_separate_quant(bind, rows):
    launch, loaded = bind
    plan = lower_store(StoreProblem(rows, 1600, 656, False))
    text = backend.emit_quant(plan, fused=False)
    assert launch("mla_kquant", problem=plan.problem) == (
        (text, "mla_kquant", plan.grid, plan.block, 0, 4), {"scalars": (), "pdl": True})
    assert loaded == [text]


@pytest.mark.parametrize("loc64", [False, True])
@pytest.mark.parametrize("stride", [656, 672])
def test_scatter_reuses_kernel_across_grids(bind, loc64, stride):
    launch, loaded = bind
    for rows in (1, 2, 8):
        plan = lower_store(StoreProblem(rows, 64, stride, loc64), scatter_only=True)
        text = backend.emit_scatter(plan)
        assert launch("mla_setkv", problem=plan.problem) == (
            (text, "mla_setkv", plan.grid, plan.block, 0, 4), {"scalars": (0,) if loc64 else (), "pdl": True})
    assert loaded == [text]


def test_scatter_single_row_wide_index_keeps_warp_launch(bind):
    launch, loaded = bind
    plan = lower_store(StoreProblem(1, 64, 656, True), scatter_only=True)
    text = backend.emit_scatter(plan)
    assert launch("mla_setkv", problem=plan.problem) == (
        (text, "mla_setkv", (1, 1, 1), (32, 1, 1), 0, 4), {"scalars": (0,), "pdl": True})
    assert loaded == [text]
