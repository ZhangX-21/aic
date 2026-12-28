"""Check bidirectional RoPE selection, layout rejection and a partial CTA."""

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

import aic
from aic.core.codegen.nvgpu.generic.rope_lowering import lower_rope
from aic.targets.nvgpu.linalg import read_linalg
from aic.targets.nvgpu.common.operators import match_rope
from aic.importer import import_fx
from tests.ops.framework.rope import rope
from aic.core.errors import PolyUnsupported


def test_rope_contract():
    args = (torch.empty(9, 57, 64, dtype=torch.bfloat16), torch.empty(128, 64), torch.arange(9))
    graph = make_fx(lambda x, f, p: rope(x, f, p, False))(*args)
    prog = read_linalg(import_fx(graph, args, strided=True)[0])
    st = prog.stmts[0]
    match = match_rope(prog)
    assert lower_rope(match, 8).grid == (65, 1, 1)
    with pytest.raises(PolyUnsupported):
        lower_rope(match, 1.5)
    match.source.strides = [57 * 65, 65, 1]
    with pytest.raises(PolyUnsupported):
        lower_rope(match, 8)
    st.tag = "rope:1"
    with pytest.raises(PolyUnsupported):
        match_rope(prog)
    st.tag = "rope:2"
    with pytest.raises(PolyUnsupported):
        match_rope(prog)
    st.tag = "rope:0"
    st.yield_name = st.in_args[0]
    with pytest.raises(PolyUnsupported):
        match_rope(prog)
    prog.stmts.append(st)
    with pytest.raises(PolyUnsupported):
        match_rope(prog)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "tokens,heads", [(1, 64), (7, 64), (9, 57), (256, 64), (1024, 64), (4096, 64), (8192, 64)]
)
@pytest.mark.parametrize("inverse", [False, True])
def test_rope_native(tokens, heads, inverse, monkeypatch):
    monkeypatch.setenv("AIC_COMPILE_MODE", "poly")
    torch._dynamo.reset()
    x = torch.randn(tokens, heads, 512, device="cuda", dtype=torch.bfloat16)[..., -64:]
    freqs = torch.randn(128, 64, device="cuda")
    positions = torch.arange(tokens, device="cuda") % 128
    compiled = torch.compile(
        lambda x, f, p: rope(x, f, p, inverse), backend=aic.aic_backend, dynamic=False
    )
    compiled(x, freqs, positions)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profiler:
        result = compiled(x, freqs, positions)
        torch.cuda.synchronize()
    kernels = [e.key for e in profiler.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    direction = "inverse" if inverse else "forward"
    assert kernels == [f"aic_k0_rope_{direction}"]
    assert torch.equal(result, rope(x, freqs, positions, inverse))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("tokens,heads", [(8, 64), (9, 57)])
@pytest.mark.parametrize("inverse", [False, True])
def test_cached_slice_offsets(tokens, heads, inverse, monkeypatch):
    monkeypatch.setenv("AIC_COMPILE_MODE", "poly")
    torch._dynamo.reset()
    data = torch.randn(tokens, heads, 512, device="cuda", dtype=torch.bfloat16)
    freqs = torch.randn(128, 64, device="cuda")
    positions = torch.arange(tokens, device="cuda")
    compiled = torch.compile(
        lambda x, f, p: rope(x, f, p, inverse), backend=aic.aic_backend, dynamic=False
    )
    tail = data[..., 448:]
    # Aligned, dense, pair-aligned, eager fallback, then native again.
    for x in (tail, tail.contiguous(), data[..., 2:66], data[..., 1:65], tail):
        result = compiled(x, freqs, positions)
        expected = rope(x, freqs, positions, inverse)
        assert torch.equal(result.view(torch.int16), expected.view(torch.int16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("width", [64, 512])
def test_unaligned_head_keeps_original_forward(width, monkeypatch):
    from aic.backend import _fw_compiler
    from tests.ops.framework.rope import q_norm_rope

    monkeypatch.setenv("AIC_COMPUTE_REGIONS", "1")
    x = torch.randn(2, 3, width + 1, device="cuda", dtype=torch.bfloat16)[..., :width]
    args = x, torch.randn(5, 64, device="cuda"), torch.arange(2, device="cuda")
    op, scalar = (rope, True) if width == 64 else (q_norm_rope, 1e-6)
    graph = make_fx(lambda a, f, p: op(a, f, p, scalar))(*args)
    run = _fw_compiler(graph, args)
    assert run == graph.forward
    assert torch.equal(run(*args), op(*args, scalar))
