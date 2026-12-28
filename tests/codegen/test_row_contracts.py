"""Shared row operators must not broaden an existing fixed-ABI Direct kernel."""
from importlib.util import find_spec

import pytest
import torch

from aic.importer.norm import layer_norm_fp32
from aic.importer.quant import weighted_rowwise_fp8_quant
from aic.importer.rope import rope_neox
from aic.importer.transform import hadamard, hadamard128
from aic import backend
from aic.targets.nvgpu.linalg import read_linalg
from aic.importer import UnsupportedOp, import_fx
from aic.importer.driver import ImportTrace
from aic.module.mla.indexer_q import indexer_q_prepare

torch.fx.wrap("layer_norm_fp32")
torch.fx.wrap("weighted_rowwise_fp8_quant")
torch.fx.wrap("rope_neox")
torch.fx.wrap("hadamard128")
torch.fx.wrap("hadamard")


pytestmark = pytest.mark.skipif(find_spec("_aic_compute") is None, reason="build the compute dialect")


def lower(fn, *args):
    trace = ImportTrace()
    text, shapes = import_fx(torch.fx.symbolic_trace(fn), args, strided=True, compute_regions=True, trace=trace)
    return read_linalg(text, fuse_special=True, trace=trace), shapes


@pytest.mark.parametrize("suffix", [(17,), (256,), (3, 7)])
def test_fp32_output(suffix):
    x = torch.randn(4, *suffix).bfloat16()
    w, b = torch.randn(suffix), torch.randn(suffix)
    fn = lambda x, w, b: layer_norm_fp32(x, w, b, 1e-5)
    p, shapes = lower(fn, x, w, b)
    assert shapes == [list(x.shape)] and p.groups[0].outputs[0].dtype == "f32"
    torch.testing.assert_close(fn(x, w, b), torch.layer_norm(x.float(), suffix, w, b), atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("n", [1, 16, 64, 128, 256])
def test_hadamard(n):
    x = torch.randn(3, n)
    fn = lambda x: hadamard(x, False)
    p, _ = lower(fn, x)
    assert len(p.stmts) == n.bit_length()
    torch.testing.assert_close(fn(fn(x)), x, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("width,rotary", [(18, 18), (65, 32), (129, 96)])
def test_rotation(width, rotary):
    x = torch.randn(2, 3, width)
    table = torch.randn(8, rotary)
    ids = torch.tensor([2, 4])
    fn = lambda x, t, i: rope_neox(x, t, i, rotary)
    p, shapes = lower(fn, x, table, ids)
    assert shapes == [list(x.shape)] and p.groups[0].kind == "rope_neox"
    a, b = x[..., :rotary].chunk(2, -1)
    c, s = table[ids][:, None].chunk(2, -1)
    expected = torch.cat([a*c - b*s, b*c + a*s, x[..., rotary:]], dim=-1)
    torch.testing.assert_close(fn(x, table, ids), expected)


@pytest.mark.parametrize("shape", [(3,), (1, 3), (2, 1), (2, 3)])
@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16, torch.float32])
def test_scale_broadcast(shape, dt):
    x = torch.randn(2, 3, 73)
    gate = torch.randn(shape, dtype=dt)
    fn = lambda x, w: weighted_rowwise_fp8_quant(x, w, 0.5)
    _, shapes = lower(fn, x, gate)
    assert shapes == [[2, 3, 73], [2, 3, 1]]
    codes, scale = fn(x, gate)
    assert codes.dtype == torch.float8_e4m3fn
    torch.testing.assert_close(scale.squeeze(-1), x.abs().amax(-1) / 448 * gate.float() * 0.5)


@pytest.mark.parametrize("gate", [torch.ones(64).bfloat16(), torch.ones(2, 64)])
def test_no_specialization_for_nonstandard_gate(gate):
    args = torch.randn(2, 64, 128).bfloat16(), gate, torch.ones(8, 64), torch.arange(2)
    p, _ = lower(lambda q, w, f, p: indexer_q_prepare(q, w, f, p, 0.01), *args)
    assert all(g.kind != "indexer_q_prepare" for g in p.groups)


def test_invalid_shapes():
    x = torch.ones(2, 15)
    with pytest.raises(ValueError):
        hadamard(x, False)
    with pytest.raises(ValueError):
        rope_neox(x, torch.ones(8, 15), torch.arange(2), 15)
    gm = torch.fx.symbolic_trace(lambda x: hadamard128(x, False))
    with pytest.raises(UnsupportedOp):
        import_fx(gm, (x,), strided=True)
    with pytest.raises(ValueError):
        weighted_rowwise_fp8_quant(x, torch.ones(2, 1), 0.5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("suffix", [(17,), (3, 7)])
def test_fp32_output_gpu(monkeypatch, suffix):
    monkeypatch.setenv("AIC_COMPUTE_REGIONS", "1")
    x = torch.randn(4, *suffix, device="cuda", dtype=torch.bfloat16)
    w, b = (torch.randn(suffix, device="cuda") for _ in range(2))
    gm = torch.fx.symbolic_trace(lambda x, w, b: (layer_norm_fp32(x, w, b, 1e-5),))
    run = backend._compile(gm, [x, w, b])
    assert run is not None
    torch.testing.assert_close(run(x, w, b)[0], torch.layer_norm(x.float(), suffix, w, b),
                               atol=2e-5, rtol=2e-5)
