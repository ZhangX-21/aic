"""Unsupported FX operations must reach eager before execution."""
import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from aic import aic_backend
from aic.importer import UnsupportedOp, import_fx


@pytest.mark.parametrize("value", [0., -0., 1e-46])
def test_zero_divisor(value):
    x = torch.arange(-2, 3, dtype=torch.float32)

    def divide(t):
        return t / value

    with pytest.raises(UnsupportedOp):
        import_fx(make_fx(divide)(x), [x])
    # Dynamo guards captured +0.0 and -0.0 as equal. Compile each graph independently.
    torch._dynamo.reset()
    actual = torch.compile(divide, backend=aic_backend, fullgraph=True, dynamic=False)(x)
    torch.testing.assert_close(actual, divide(x), equal_nan=True)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two GPUs")
def test_cross_device_copy():
    def move(t):
        return t.to("cuda:1") + 1

    x = torch.arange(8, device="cuda:0", dtype=torch.float32)
    with pytest.raises(UnsupportedOp):
        import_fx(make_fx(move)(x), [x], strided=True)
    actual = torch.compile(move, backend=aic_backend, fullgraph=True, dynamic=False)(x)
    torch.testing.assert_close(actual, move(x))


def test_mixed_input_devices():
    x = torch.ones(4)
    gm = make_fx(torch.add)(x, x.clone())
    with pytest.raises(UnsupportedOp, match="mixed input devices"):
        import_fx(gm, [x, x.to("meta")])


def test_scalar_division_retains_division():
    x = torch.arange(8, dtype=torch.float32)
    text, _ = import_fx(make_fx(lambda t: t / 3.)(x), [x])
    assert "arith.divf" in text


def test_compiler_does_not_register_torch_ops():
    import subprocess
    import sys

    subprocess.run([sys.executable, "-c", """
import torch
before = set(torch._C._dispatch_get_all_op_names())
import aic
registered = set(torch._C._dispatch_get_all_op_names()) - before
assert not any(name.startswith(("fixture_fx::", "fixture_fx::")) for name in registered)
"""], check=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_scalar_division_matches_aten_rounding():
    x = torch.arange(256, dtype=torch.float32, device="cuda")
    fn = torch.compile(lambda t: t / 3., backend=aic_backend, fullgraph=True, dynamic=False)
    assert torch.equal(fn(x), x / 3.)
    for divisor in (0., 1e-46, 1e-40):
        with pytest.raises(UnsupportedOp):
            import_fx(make_fx(lambda t: t / divisor)(x), [x])
