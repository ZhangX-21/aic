"""Check a small elementwise expression against PyTorch on the CPU."""

import torch

import aic


def f(x, y):
    return torch.relu(x * y + x - y)


if __name__ == "__main__":
    torch.manual_seed(0)
    x, y = torch.randn(32, 48), torch.randn(32, 48)
    compiled = torch.compile(f, backend=aic.aic_backend)
    torch.testing.assert_close(compiled(x, y), f(x, y))
    print("The result matches PyTorch eager execution.")
