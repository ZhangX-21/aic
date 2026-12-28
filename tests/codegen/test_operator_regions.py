"""Preserve the callable while exposing its full Linalg semantics to the backend."""
from importlib.util import find_spec
from unittest.mock import patch

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from aic import backend
from aic.targets.nvgpu.linalg import read_linalg
from aic.importer import import_fx
from aic.importer.driver import ImportTrace

pytestmark = pytest.mark.skipif(find_spec("_aic_compute") is None, reason="requires compute dialect")


def chain(z, a, b, residual):
    return ((torch.addmm(z, a, b) + residual).relu(),)


def inputs(m=8, k=16, device="cpu"):
    return tuple(torch.ones(*shape, device=device) for shape in [(m,), (m, k), (k, m), (m, m)])


@pytest.fixture(autouse=True)
def enable(monkeypatch):
    for key, value in dict(AIC_COMPUTE_REGIONS=1, AIC_FUSE=1, AIC_MLIR_PRE=0, AIC_COMPILE_MODE="auto",
                           AIC_TF32=0).items():
        monkeypatch.setenv(key, str(value))


@pytest.fixture
def disable_tf32():
    previous = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def test_addmm_hierarchy(tmp_path):
    args = inputs()
    gm = make_fx(chain)(*args)
    trace = ImportTrace()
    text, _ = import_fx(gm, args, strided=True, compute_regions=True, trace=trace)
    original = read_linalg(text)
    selected = read_linalg(text, fuse_special=True, trace=trace, dump_dir=tmp_path)
    group, = selected.groups
    assert group.kind == "addmm"
    assert tuple(original.groups) == group.children
    assert [c.kind for c in group.children] == ["addmm", "add", "relu"]
    assert [len(c.stmts) for c in group.children] == [3, 1, 1]
    assert selected.stmts == original.stmts
    assert all(a is b for a, b in zip(group.stmts, selected.stmts, strict=True))
    assert group.children[0].outputs[0] is group.children[1].stmts[0].ins[0].array
    assert group.outputs == group.children[-1].outputs
    assert trace.nodes[trace.candidates[0].root].target == torch.ops.aten.addmm.default
    assert text.count('"aic.compute"') == 3
    assert (tmp_path / "1_fused.mlir").read_text().count('"aic.compute"') == 1


def test_external_result_preserves_root():
    def shared(z, a, b, r):
        x = torch.addmm(z, a, b)
        return x, (x + r).relu()

    args = inputs()
    text, _ = import_fx(make_fx(shared)(*args), args, strided=True, compute_regions=True)
    root, suffix = read_linalg(text, fuse_special=True).groups
    assert root.kind == "addmm" and not root.children
    assert [g.kind for g in suffix.children] == ["add", "relu"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_mixed_and_original(monkeypatch, disable_tf32):
    if torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("calibrated SM100")
    monkeypatch.setenv("AIC_EPILOGUE", "0")
    args = inputs(256, 4096, "cuda")
    gm = make_fx(chain)(*args)
    original = gm.code
    run = backend._fw_compiler(gm, args)
    assert run != gm.forward
    targets = [n.target for n in run.__self__.graph.nodes]
    assert targets.count(torch.ops.aten.addmm.default) == 1
    assert torch.ops.aten.mm.default not in targets and torch.ops.aten.add.Tensor not in targets
    assert any(n.op == "call_module" for n in run.__self__.graph.nodes)
    torch.testing.assert_close(run(*args)[0], chain(*args)[0])
    from aic.core.implementations import implementations

    with patch.object(implementations, "bind", return_value=None):
        assert backend._compile(gm, args) is None
        fallback = backend._fw_compiler(gm, args)
        assert fallback == gm.forward
        torch.testing.assert_close(fallback(*args)[0], chain(*args)[0])
    assert gm.code == original


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_unmeasured_tail_keeps_original(monkeypatch):
    monkeypatch.setenv("AIC_EPILOGUE", "0")
    args = inputs(128, 256, "cuda")
    assert backend._compile(make_fx(chain)(*args), args) is None


def test_disabled_fusion_preserves_operator(monkeypatch):
    monkeypatch.setenv("AIC_FUSE", "0")
    args = inputs()
    gm = make_fx(chain)(*args)
    wrapped, _ = import_fx(gm, args, strided=True, compute_regions=True)
    plain, _ = import_fx(gm, args, strided=True, compute_regions=False)
    prog = read_linalg(wrapped, fuse_special=True)
    assert [op.kind for op in prog.groups] == ["addmm", "add", "relu"]
    assert prog.stmts == read_linalg(plain).stmts


@pytest.mark.parametrize("option", ["alpha", "beta"])
def test_nondefault_addmm_parameters_preserve_original(monkeypatch, option):
    monkeypatch.setattr(backend, "_TARGET", "cpu")
    args = inputs()[:3]
    gm = make_fx(lambda z, a, b: (torch.addmm(z, a, b, **{option: 2}),))(*args)
    original = gm.code
    assert backend._compile(gm, args) is None
    assert gm.code == original
    torch.testing.assert_close(backend._fw_compiler(gm, args)(*args)[0], torch.addmm(*args, **{option: 2}))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_whole_addmm_epilogue_keeps_fx_untouched(monkeypatch, disable_tf32):
    if torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("calibrated SM100")
    monkeypatch.setenv("AIC_EPILOGUE", "1")
    monkeypatch.setenv("AIC_MM_SLICED_K", "1")
    args = inputs(256, 4096, "cuda")
    for t in args:
        t.random_(0, 5).sub_(2)
    gm = make_fx(chain)(*args)
    before = gm.code
    with patch("aic.core.contraction.match_contraction", side_effect=AssertionError("unexpected body match")), \
            patch.object(backend, "_compile_regions", side_effect=AssertionError("unexpected local fallback")), \
            patch("aic.targets.nvgpu.poly.build_gpu_module", side_effect=AssertionError("unexpected Poly")):
        run = backend._compile(gm, args)
    assert run is not None and gm.code == before
    torch.testing.assert_close(run(*args)[0], gm.forward(*args)[0], rtol=0, atol=0)
