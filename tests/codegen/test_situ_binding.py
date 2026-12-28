"""The matched SiTU plan determines the output pointer count."""
import pytest

from aic.core.implementations import implementations
from aic.targets.nvgpu.linalg import read_linalg
from aic.targets.nvgpu.sm100 import situ_quant as backend
from aic.problems.mlp.situ_quant import SituQuantProblem
from aic.importer.mlp.situ_quant import import_situ


@pytest.mark.parametrize("regions", [False, True])
@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("aux", [False, True])
@pytest.mark.parametrize("rows", [1, 8])
def test_situ_launch(monkeypatch, regions, fast, aux, rows):
    problem = SituQuantProblem(rows, return_activation=aux, fast_activation=fast)
    program = read_linalg(import_situ(problem, regions=regions))
    monkeypatch.setattr(backend, "load_kernels", lambda text: text)
    monkeypatch.setattr(backend, "Launcher", lambda *args: args)
    plan, module, launch = implementations.bind(
        "situ_quant", backend="nvgpu", route="kernel", exact=True, program=program, problem=problem,
    )
    assert plan.problem == problem
    assert module == backend.emit_situ_quant(plan)
    assert launch == (module, "situ_mxfp8", plan.grid, plan.block, 0, 4 if aux else 3)


def test_situ_declines_empty_binding(monkeypatch):
    import torch
    from aic.module.mlp.situ_quant import SituQuant
    from aic.core.errors import PolyUnsupported

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 0))
    monkeypatch.setattr(implementations, "bind", lambda *a, **kw: None)
    with pytest.raises(PolyUnsupported, match="SiTU"):
        SituQuant(1)
