"""Measure warm PyTorch CUDA operation baselines on the visible device."""
import argparse
import statistics

import torch


def time_case(label, operation, work, unit, args):
    for _ in range(10):
        operation()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    end.record()
    end.synchronize()
    samples = []
    for _ in range(args.rounds):
        start.record()
        for _ in range(args.repeats):
            operation()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1e3 / args.repeats)
    us = statistics.median(samples)
    print(label, "us", [round(v, 3) for v in samples],
          f"median={us:.3f} us, {work / us / 1e6:.3f} {unit}", flush=True)


def memory(args):
    size = args.mib * 1024 * 1024
    src = torch.randn(size // 4, device="cuda")
    dst = torch.empty_like(src)
    print("FP32 buffer MiB", args.mib)
    time_case("copy (read + write)", lambda: dst.copy_(src), 2 * size, "TB/s", args)
    time_case("fill (write)", lambda: dst.fill_(1), size, "TB/s", args)
    time_case("sum (read)", src.sum, size, "TB/s", args)


def gemm(args):
    n = args.n
    print("square GEMM N", n)
    for name, dtype, tf32 in (("fp16", torch.float16, False), ("bf16", torch.bfloat16, False),
                              ("tf32 allowed", torch.float32, True), ("fp32", torch.float32, False)):
        torch.backends.cuda.matmul.allow_tf32 = tf32
        a, b = [torch.randn(n, n, device="cuda", dtype=dtype) for _ in range(2)]
        c = torch.empty_like(a)
        time_case(name, lambda: torch.mm(a, b, out=c), 2 * n**3, "TFLOP/s", args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--mib", type=int, help="FP32 buffer size per tensor in MiB")
    group.add_argument("--n", type=int, help="Square GEMM dimension")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=50)
    args = parser.parse_args()
    if min(args.rounds, args.repeats, args.n if args.n is not None else args.mib) < 1:
        parser.error("Sizes and counts must be positive")
    torch.manual_seed(42)
    print(torch.cuda.get_device_name(), "CC", torch.cuda.get_device_capability(),
          "PyTorch", torch.__version__, "CUDA", torch.version.cuda,
          "repeats", args.repeats, "rounds", args.rounds)
    if args.mib:
        memory(args)
    else:
        gemm(args)


if __name__ == "__main__":
    main()
