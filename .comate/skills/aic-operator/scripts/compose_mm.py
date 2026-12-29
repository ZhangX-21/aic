"""One AIC kernel, two calls. Run from the AIC root on a supported CUDA device."""
import os
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path.cwd()))
import torch

from aic.targets.nvgpu.matmul.dispatch import standalone_program
from aic.targets.nvgpu.matmul.runtime import bind_program
from aic.targets.nvgpu.runtime import Launcher
from aic.problems.matmul import MatmulProblem
from aic.sched.nvgpu.target import NvidiaTarget, resolve_chip


class TwoMatmuls(torch.nn.Module):
    """Inference example for one static square shape on one device."""

    def __init__(self, size, device):
        super().__init__()
        self.size, self.device = size, device
        target = NvidiaTarget(resolve_chip(None, device))
        program = standalone_program(MatmulProblem(size, size, size), target, tf32=True)
        if (program is None or program.padding or program.reduction or program.workspace
                or program.product.split_k != 1):
            raise RuntimeError("This demo needs one independent product kernel")
        self.mm = bind_program(program, target)
        print(target.chip, "grid", program.product.grid, "block", program.product.block)

    def forward(self, x, w1, w2):
        if (torch.cuda.current_device() != self.device.index or
                any(t.device != self.device or t.dtype != torch.float32 or
                    t.layout != torch.strided or t.shape != (self.size, self.size) or
                    not t.is_contiguous() or t.data_ptr() % 16 or t.is_neg() or t.requires_grad
                    for t in (x, w1, w2))):
            return (x @ w1) @ w2
        h = self.mm(x, w1)[0]
        return self.mm(h, w2)[0]


def main():
    if os.getenv("AIC_TF32") != "1":
        raise SystemExit("Set AIC_TF32=1 for this TF32 example")
    torch.manual_seed(13)
    x, w1, w2 = [torch.randn(1024, 1024, device="cuda") for _ in range(3)]
    model = TwoMatmuls(1024, x.device)
    original = Launcher.__call__
    calls = []

    def count(self, *args, **kwargs):
        original(self, *args, **kwargs)
        calls.append(self.name)

    def check(label, actual, ref, expected):
        torch.cuda.synchronize()
        err = ((actual.double() - ref).norm() / ref.norm()).item()
        print(label, "AIC launches", calls, "relative L2", err)
        if (calls != ["aic_mm"] * expected or not err < 1e-3 or
                actual.shape != ref.shape or actual.dtype != x.dtype or actual.device != x.device):
            raise AssertionError(label)
        calls.clear()

    h = x.double() @ w1.double()
    with patch.object(Launcher, "__call__", count):
        check("kernel", model.mm(x, w1)[0], h, 1)
        check("module", model(x, w1, w2), h @ w2.double(), 2)
        check("fallback", model(x, w1, w2.T), h @ w2.T.double(), 0)


if __name__ == "__main__":
    main()
