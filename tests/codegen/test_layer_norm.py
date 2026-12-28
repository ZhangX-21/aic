"""Public LayerNorm contracts and actual execution, including native statistics."""
import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from aic import backend
from aic.targets.nvgpu.linalg import read_linalg
from aic.importer import UnsupportedOp, import_fx


def test_keyword_default_and_tuple():
    x = torch.ones(4, 3, 7)
    gm = torch.fx.symbolic_trace(lambda x: torch.ops.aten.layer_norm.default(input=x, normalized_shape=[3, 7]))
    text, shapes = import_fx(gm, [x], strided=True)
    assert shapes == [[4, 3, 7]]
    assert "math.rsqrt" in text
    gm = torch.fx.symbolic_trace(lambda x: torch.ops.aten.native_layer_norm.default(x, [3, 7], None, None, 1e-6))
    _, shapes = import_fx(gm, [x], strided=True)
    assert shapes == [[4, 3, 7], [4, 1, 1], [4, 1, 1]]


@pytest.mark.parametrize("shape,eps", [([], 1e-5), ([3], 1e-5), ([7], float("nan")), ([7], float("inf"))])
def test_invalid_contract(shape, eps):
    gm = torch.fx.symbolic_trace(lambda x: torch.ops.aten.layer_norm.default(x, shape, None, None, eps))
    with pytest.raises(UnsupportedOp):
        import_fx(gm, [torch.ones(4, 7)], strided=True)


def test_affine_contract():
    gm = torch.fx.symbolic_trace(lambda x, w, b: torch.ops.aten.layer_norm.default(x, [7], w, b))
    for w, b in [(torch.ones(7), torch.ones(7)), (torch.ones(7).half(), torch.ones(6).half())]:
        with pytest.raises(UnsupportedOp):
            import_fx(gm, [torch.ones(4, 7).half(), w, b], strided=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("suffix", [(17,), (128,), (3, 7)])
@pytest.mark.parametrize("affine", ["both", "none", "weight", "bias"])
def test_native_gpu(monkeypatch, dtype, suffix, affine):
    monkeypatch.setenv("AIC_COMPUTE_REGIONS", "1")
    monkeypatch.setenv("AIC_COMPILE_MODE", "auto")
    gen = torch.Generator(device="cuda").manual_seed(314)

    def sample(shape):
        return torch.randn(shape, generator=gen, device="cuda", dtype=dtype)

    args = [sample((4, *suffix))]
    args[0][0].fill_(1)
    if affine in ("both", "weight"):
        args.append(sample(suffix))
    if affine in ("both", "bias"):
        args.append(sample(suffix))

    def fn(x, *params):
        w = params[0] if affine in ("both", "weight") else None
        b = params[-1] if affine in ("both", "bias") else None
        return torch.ops.aten.native_layer_norm.default(x, suffix, w, b, 1e-5)

    gm = make_fx(fn)(*args)
    text, _ = import_fx(gm, args, strided=True, compute_regions=True)
    group, = read_linalg(text, fuse_special=True).groups
    assert group.kind == "layer_norm" and len(group.outputs) == 3
    run = backend._compile(gm, args)
    assert run is not None
    for actual, expected in zip(run(*args), fn(*args), strict=True):
        tol = {torch.float32: 2e-5, torch.float16: 1e-3, torch.bfloat16: 8e-3}[expected.dtype]
        torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_single_output_gpu(monkeypatch):
    monkeypatch.setenv("AIC_COMPUTE_REGIONS", "1")
    gm = torch.fx.symbolic_trace(lambda x: (torch.ops.aten.layer_norm.default(x, [17]),))
    x = torch.randn(9, 17, device="cuda")
    run = backend._compile(gm, [x])
    assert run is not None
    torch.testing.assert_close(run(x)[0], gm(x)[0], atol=2e-5, rtol=2e-5)
