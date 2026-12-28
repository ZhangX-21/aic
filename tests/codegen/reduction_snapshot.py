"""Compare Poly kernel text, launches and errors across reduction changes."""

import hashlib

import torch
from torch.fx.experimental.proxy_tensor import make_fx

from aic.targets.nvgpu.program import GpuProgram
from aic.importer import import_fx


def main():
    torch.manual_seed(13)
    cases = [
        ("sum", lambda x: x.sum(-1), (7, 67)),
        ("mean", lambda x: x.mean(-1), (7, 66)),
        ("amax", lambda x: x.amax(-1), (7, 1024)),
        ("softmax", lambda x: x.softmax(-1), (7, 127)),
        ("col_sum", lambda x: x.sum(-2), (2, 257, 16)),
        ("col_amax", lambda x: x.amax(-2), (257, 67)),
        ("rms", lambda x: x * torch.rsqrt((x * x).mean(-1, True) + 1e-5), (7, 1024)),
    ]
    for name, fn, shape in cases:
        x = torch.randn(shape, device="cuda")
        prog = GpuProgram(*import_fx(make_fx(fn)(x), (x,), strided=True))
        kernels = [(s.grid, s.block, hashlib.sha256(s.text.encode()).hexdigest()[:16]) for s in prog.specs]
        actual, expected = prog(x)[0], fn(x)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=3e-5)
        print(name, shape, kernels, (actual - expected).abs().max().item())


if __name__ == "__main__":
    main()
