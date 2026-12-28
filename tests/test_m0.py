"""Compare AIC with PyTorch eager execution on CPU or CUDA."""

import os

import torch

import aic

DEVICE = os.environ.get("AIC_TEST_DEVICE", "cpu")


TF32 = os.environ.get("AIC_TF32", "0") == "1"  # tensor-core path rounds inputs to TF32


def check(name, mod, *inputs, atol=1e-4, rtol=1e-4):
    if TF32:
        atol = rtol = 3e-2
    mod = mod.eval()
    with torch.no_grad():
        ref = mod(*inputs)
        torch._dynamo.reset()
        out = torch.compile(mod.to(DEVICE), backend=aic.aic_backend)(
            *[x.to(DEVICE) for x in inputs]
        ).cpu()
    ok = torch.allclose(out, ref, atol=atol, rtol=rtol)
    err = (out - ref).abs().max().item()
    print(f"{'PASS' if ok else 'FAIL'}  {name:28s} max_abs_err={err:.2e}")
    return ok


class Elem(torch.nn.Module):
    def forward(self, x, y):
        return torch.relu(x * y + x - y)


class Bcast(torch.nn.Module):
    def forward(self, x, b):
        return x + b


class MM(torch.nn.Module):
    def forward(self, a, b):
        return a @ b


class MLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = torch.nn.Linear(64, 128)
        self.l2 = torch.nn.Linear(128, 10)

    def forward(self, x):
        return self.l2(torch.relu(self.l1(x)))


def test_compiled_programs():
    torch.manual_seed(0)
    results = [
        check("elementwise", Elem(), torch.randn(32, 48), torch.randn(32, 48)),
        check("broadcast add", Bcast(), torch.randn(16, 24), torch.randn(24)),
        check("matmul", MM(), torch.randn(37, 53), torch.randn(53, 29)),
        check("mlp (linear+relu)", MLP(), torch.randn(8, 64)),
    ]
    assert all(results)


if __name__ == "__main__":
    test_compiled_programs()
