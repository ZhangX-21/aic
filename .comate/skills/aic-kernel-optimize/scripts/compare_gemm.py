"""Compare PyTorch and AIC for a small-integer FP32 epilogue or scaled FP8 GEMM."""
import argparse
import os
from pathlib import Path
import re
import statistics
import sys
from unittest.mock import patch

import torch
from torch.fx.experimental.proxy_tensor import make_fx


def measure(fn, repeats):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / repeats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("epilogue", "fp8"))
    parser.add_argument("--shape", type=int, nargs=3, metavar="DIM", help="M N K")
    parser.add_argument("--scales", choices=("tensor", "row", "block"), help="FP8 only, default tensor")
    parser.add_argument("--dump", required=True, type=Path, help="New dump directory")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=50)
    args = parser.parse_args()
    epilogue = args.case == "epilogue"
    m, n, k = args.shape or ((256, 256, 4096) if epilogue else (512, 512, 512))
    if epilogue and args.scales:
        parser.error("--scales is specific to fp8")
    if args.scales == "block" and (m % 256 or n % 128 or k % 512):
        parser.error("Block scaling needs M % 256 == N % 128 == K % 512 == 0")
    if min(m, n, k, args.rounds, args.repeats) < 1 or k > 65536:
        parser.error("Use positive dimensions and counts with K <= 65536")
    args.dump.mkdir(parents=True, exist_ok=False)
    os.environ.update(AIC_TARGET="cuda", AIC_COMPUTE_REGIONS="1", AIC_DUMP_DIR=str(args.dump.resolve()))
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from aic import backend

    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = os.environ.get("AIC_TF32") == "1"

    def matrix(*shape):
        return torch.randint(-2, 3, shape, device="cuda").float()

    a = matrix(m, k)
    reference = "torch"
    if epilogue:
        inputs = (a, matrix(k, n), matrix(n))

        def operation(x, w, b):
            return (torch.relu(x @ w + b),)
    elif args.scales == "block":
        # This test-only custom op provides an independent, explicit dequantization oracle.
        from tests.ops.framework.fp8 import fp8_block_gemm

        reference = "fixture_reference"
        sa = torch.randint(126, 129, (m, k // 128), device="cuda", dtype=torch.uint8)
        sb = torch.randint(126, 129, (n // 128, k // 128), device="cuda", dtype=torch.uint8)
        inputs = (a.to(torch.float8_e4m3fn), matrix(n, k).to(torch.float8_e4m3fn), sa, sb)

        def operation(x, w, sa, sb):
            return (fp8_block_gemm(x, w, sa, sb),)
    else:
        dtype = torch.float8_e4m3fn
        if args.scales == "row":
            sa = torch.exp2(torch.randint(-1, 2, (m, 1), device="cuda").float())
            sb = torch.exp2(torch.randint(-1, 2, (1, n), device="cuda").float())
        else:
            sa = torch.tensor(0.5, device="cuda")
            sb = torch.tensor(0.25, device="cuda")
        inputs = (a.to(dtype), matrix(n, k).to(dtype), sa, sb)

        def operation(x, w, sa, sb):
            return (torch._scaled_mm(x, w.t(), scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16),)

    graph = make_fx(operation)(*inputs)
    compiled = backend._compile(graph, inputs)
    if compiled is None:
        raise RuntimeError("AIC declined the graph")

    cases = {reference: lambda: operation(*inputs)[0], "aic": lambda: compiled(*inputs)[0]}
    if epilogue:
        def mm(x, w):
            return (x @ w,)

        # Preserve the first dump before compiling the standalone product.
        product_dump = args.dump / "standalone"
        product_dump.mkdir()
        with patch.object(backend, "_DUMP_DIR", str(product_dump.resolve())):
            product = backend._compile(make_fx(mm)(*inputs[:2]), inputs[:2])
        if product is None:
            raise RuntimeError("AIC declined the standalone product")
        cases["separate"] = lambda: torch.relu(product(*inputs[:2])[0] + inputs[2])

    expected = cases[reference]()
    for label, fn in cases.items():
        for _ in range(5):
            torch.testing.assert_close(fn(), expected, rtol=0, atol=0)
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            fn()
            torch.cuda.synchronize()
        names = [e.key for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
        print(label, "CUDA events", names)
        if not names:
            raise RuntimeError("Missing CUDA events")
        if label != reference:
            base = args.dump if label == "aic" else product_dump
            entries = {symbol for file in base.glob("*.ptx")
                       for symbol in re.findall(r"\.entry\s+([\w$]+)", file.read_text())}
            if not entries.intersection(names):
                raise RuntimeError(f"No generated entry {entries} found in CUDA events for {label}")
    print("Device", torch.cuda.get_device_name(), "torch", torch.__version__, "M N K", m, n, k)
    if reference == "fixture_reference":
        print("Block scale oracle passed. Only AIC is timed. No library speedup is inferred.")
        del cases[reference]
    times = {key: [] for key in cases}
    for r in range(args.rounds):
        order = list(cases)
        for key in order[r % len(order):] + order[:r % len(order)]:
            times[key].append(measure(cases[key], args.repeats))
    for name, values in times.items():
        print(name, "warm stream us", [round(v, 3) for v in values], "median", round(statistics.median(values), 3))


if __name__ == "__main__":
    main()
