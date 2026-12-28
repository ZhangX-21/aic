"""Compare registered cache launches with the original kernel ABIs."""
import pytest

from aic.core.implementations import implementations
from aic.targets.nvgpu.sm100.mla import metadata_binding as backend
from aic.problems.mla.meta import MetaProblem
from aic.core.codegen.nvgpu.sm100.mla.cache_lowering import lower_expand, lower_meta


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


@pytest.mark.parametrize("variant", [(), (128, 64, False, False), (128, 64, True, False), (128, 64, True, True)])
def test_metadata(bind, variant):
    launch, loaded = bind
    for rows in (3, 6):
        if variant:
            plan = lower_meta(MetaProblem(rows, rows, *variant[:2]), mapped=variant[2], ragged=variant[3])
            text = backend.emit_window(plan)
            name, count, scalars = "mla_window_rows", 6, (rows, rows, rows, 8, 8)
        else:
            plan = lower_expand(rows)
            text = backend.emit_expand(plan)
            name, count, scalars = "mla_seqlens_expand", 3, (rows * 6,)
        assert launch("mla_metadata", variant=variant, problem=MetaProblem(rows, rows, *variant[:2]) if variant else rows, scalars=scalars) == (
            (text, name, (plan.blocks, 1, 1), (plan.threads, 1, 1), 0, count, scalars), {})
    assert loaded == [text]
