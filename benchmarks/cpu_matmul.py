"""Compare warm call latency for a single FP32 matrix product on one CPU thread."""

import argparse
import os
from pathlib import Path
import platform
import tempfile

import torch
from torch.utils.benchmark import Timer

import aic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=128, help="Side length of both matrices")
    args = parser.parse_args()
    n = args.size
    if n < 1:
        parser.error("--size must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(0)
    a, b = torch.randn(n, n), torch.randn(n, n)
    os.environ["AIC_TARGET"] = "cpu"
    os.environ["AIC_SCHEDULE"] = "base"
    with tempfile.TemporaryDirectory() as directory:
        # A single mm and a fresh dump distinguish compilation from eager fallback.
        os.environ["AIC_DUMP_DIR"] = directory
        compiled = torch.compile(torch.mm, backend=aic.aic_backend, fullgraph=True)
        result = compiled(a, b)
        if not (Path(directory) / "1_llvm.mlir").is_file():
            raise RuntimeError("No CPU lowering was recorded. Skipping timing.")
        torch.testing.assert_close(result, torch.mm(a, b), rtol=1e-4, atol=1e-4)

        print(f"{platform.machine()} | Python {platform.python_version()} | torch {torch.__version__}")
        print(f"CPU | FP32 | {n} x {n} | 1 thread | median per call, compilation excluded")
        for label, fn in (("PyTorch eager", torch.mm), ("AIC base", compiled)):
            timer = Timer("fn(a, b)", globals={"fn": fn, "a": a, "b": b}, num_threads=1)
            timing = timer.blocked_autorange(min_run_time=0.5)
            print(f"{label:14s} {timing.median * 1e6:9.2f} us")


if __name__ == "__main__":
    main()
