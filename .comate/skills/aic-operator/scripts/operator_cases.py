"""Verify Linalg and optionally profile and time RMSNorm, Softmax or Matmul on CUDA."""
import argparse
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch.fx.experimental.proxy_tensor import make_fx


def inputs(case, shape, device):
    if case == "rmsnorm":
        m, h = shape
        torch.manual_seed(m + h)
        x = (2 * torch.randn(m, h, device=device)).bfloat16()
        w = (1 + 0.1 * torch.randn(h, device=device)).bfloat16()
        return torch_rms, (x, w)
    torch.manual_seed(13)
    if case == "softmax":
        return torch_softmax, (torch.randn(*shape, device=device),)
    m, n, k = shape
    return torch.mm, (torch.randn(m, k, device=device), torch.randn(k, n, device=device))


def torch_rms(x, w):
    return torch.nn.functional.rms_norm(x, (x.shape[-1],), w, 1e-6)


def torch_softmax(x):
    return torch.softmax(x, dim=-1)


def verify_ir(case, source, shape):
    from aic.problems.reduction import ReductionOp
    from aic.core.contraction import match_contraction
    from aic.fusion.reduce import match_rowreduce
    from aic.targets.nvgpu.linalg import read_linalg

    required = {
        "rmsnorm": ("arith.mulf", "arith.divf", "math.rsqrt", "arith.truncf"),
        "softmax": ("arith.maximumf", "arith.subf", "math.exp2", "arith.addf", "arith.divf"),
        "matmul": ("linalg.matmul",),
    }[case]
    for token in ("linalg.fill", *required):
        if token not in source:
            raise AssertionError(f"Missing {token} in imported IR")
    prog = read_linalg(source)
    if os.environ.get("AIC_COMPUTE_REGIONS") == "1":
        expected = "rms_norm" if case == "rmsnorm" else case
        if [g.kind for g in prog.groups] != [expected]:
            raise AssertionError(f"Expected one {expected} region, got {[g.kind for g in prog.groups]}")
        group, = prog.groups
        print("compute region", group.kind, group.origin, len(group.stmts), "statements")
    # Inspect the reduction before GPU grouping removes the internal buffers.
    match = match_contraction if case == "matmul" else match_rowreduce
    roots = [st for st in prog.stmts if match(st)]
    if case == "matmul":
        if len(roots) != 1:
            raise AssertionError("Expected one contraction")
        expected_axes = [[0, 2], [2, 1], [0, 1]]
    else:
        expected_axes = [[0, 1], [0, ("c", 0)]]
        expected = [ReductionOp.SUM] if case == "rmsnorm" else [ReductionOp.MAXIMUM, ReductionOp.SUM]
        if [match(st) for st in roots] != expected or "math.powf" in source:
            raise AssertionError("Unexpected reduction sequence or power operation")
    for root in roots:
        axes = [op.dims for op in [*root.ins, root.out]]
        print("root", root.bounds, root.iters, "input/output axes", axes, "match", match(root))
        if tuple(root.bounds) != tuple(shape) or axes != expected_axes:
            raise AssertionError("Unexpected iteration domain or indexing maps")


def ulp_diff(a, b):
    """BF16 distance on finite inputs, treating the two encodings of zero as equal."""
    def ordered(t):
        if t.dtype != torch.bfloat16 or not torch.isfinite(t).all():
            raise AssertionError("Expected finite BF16 results")
        bits = t.view(torch.int16).int()
        return torch.where(bits < 0, -32768 - bits, bits)

    return (ordered(a) - ordered(b)).abs()


def graph_time(fn):
    """Return average hot and median cache-flushed CUDA Graph replay times in us."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = fn()  # Keep the captured output alive through replay.

        def measure(repeats):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(repeats):
                graph.replay()
            end.record()
            end.synchronize()
            return start.elapsed_time(end) * 1000 / repeats

        for _ in range(20):
            graph.replay()
        hot = measure(200)
        scratch = torch.empty(256 << 20, device="cuda", dtype=torch.uint8)
        cold = []
        for _ in range(51):
            scratch.fill_(1)
            cold.append(measure(1))
        del output
        return hot, sorted(cold)[len(cold) // 2]


def check_values(case, args, eager, result):
    if (result.shape, result.stride(), result.dtype, result.device) != (
            eager.shape, eager.stride(), eager.dtype, eager.device):
        raise AssertionError("Output contract changed")
    if case == "rmsnorm":
        x, w = (t.double() for t in args)
        ref = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * w).float().bfloat16()
        dist = ulp_diff(result, eager)
        print("AIC vs torch BF16 differences", dist.count_nonzero().item(), "/", dist.numel(),
              "max ULP", dist.max().item(), "AIC vs ref64 max ULP", ulp_diff(result, ref).max().item())
        if dist.max().item() > 1:
            raise AssertionError("RMSNorm exceeds 1 BF16 ULP vs torch")
    elif case == "softmax":
        print("Softmax max absolute error", (result - eager).abs().max().item())
        torch.testing.assert_close(result, eager, rtol=1e-4, atol=3e-5)
    else:
        ref = torch.mm(args[0].double(), args[1].double()).float()
        for label, out in (("torch", eager), ("AIC", result)):
            error = ((out - ref).norm() / ref.norm()).item()
            print(label, "relative L2 vs ref64", error, "elements", ref.numel())
            if not error < 1e-3:
                raise AssertionError("TF32 relative L2 exceeds the random-input tolerance")


def run_cuda(opts, fn, args):
    import aic
    from aic.targets.nvgpu import poly

    if opts.case == "matmul":
        torch.backends.cuda.matmul.allow_tf32 = True
    eager = fn(*args)
    specs = []
    build = poly.build_gpu_module

    def trace(*params, **kwargs):
        source, kernels = build(*params, **kwargs)
        specs.extend(kernels)
        return source, kernels

    compiled = torch.compile(fn, backend=aic.aic_backend, fullgraph=True, dynamic=False)
    with patch.object(poly, "build_gpu_module", trace):
        compiled(*args)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        result = compiled(*args)
        torch.cuda.synchronize()
    names = [e.key for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    print("CUDA kernels", names)
    for spec in specs:
        print(spec.name, "grid", spec.grid, "block", spec.block, "dynamic smem", spec.smem)
        if hasattr(spec, "reduction_plan"):
            print(spec.reduction_plan)
    expected = [s.name for s in specs] if opts.mode == "poly" else ["aic_mm"]
    if not expected or names != expected:
        raise AssertionError(f"Expected {expected}, got {names}. Check fallback and auxiliary launches.")
    if opts.case == "rmsnorm":
        reduction, = [s for s in specs if hasattr(s, "reduction_plan")]
        if reduction.reduction_plan.problem.normalize != (os.getenv("AIC_ROWNORM", "1") == "1"):
            raise AssertionError("Unexpected row normalization grouping")
    elif opts.case == "softmax":
        from aic.problems.reduction import ReductionOp
        from aic.sched.nvgpu.common.reduction import softmax_fits

        fused = os.getenv("AIC_SOFTMAX", "1") == "1" and softmax_fits(opts.shape[-1])
        operations = [s.reduction_plan.problem.operation for s in specs if hasattr(s, "reduction_plan")]
        if operations != ([ReductionOp.SOFTMAX] if fused else [ReductionOp.MAXIMUM, ReductionOp.SUM]):
            raise AssertionError(f"Unexpected Softmax grouping: {operations}")
        if fused and len(names) != 1:
            raise AssertionError("Fused Softmax should launch one kernel")
    else:
        ptx = (opts.dump / "kernels.ptx").read_text()
        mma = next((line.strip() for line in ptx.splitlines()
                    if ("mma.sync." in line or "tcgen05.mma." in line) and "tf32" in line), None)
        if not mma:
            raise AssertionError("No TF32 matrix multiply instruction found")
        print("PTX", mma)
    source = (opts.dump / "0_input.mlir").read_text()
    verify_ir(opts.case, source, opts.shape)
    check_values(opts.case, args, eager, result)
    candidates = [("torch", fn), ("AIC", compiled)]
    for i in range(opts.bench):
        for label, candidate in candidates:
            hot, cold = graph_time(lambda: candidate(*args))
            print(f"round {i + 1} {label} hot={hot:.3f} cold={cold:.3f} us")
        candidates.reverse()
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = {"rmsnorm": [1024, 4096], "softmax": [1024, 1024], "matmul": [1024] * 3}
    parser.add_argument("case", choices=defaults)
    parser.add_argument("--shape", type=int, nargs="+", help="M H for RMSNorm or Softmax, M N K for Matmul")
    parser.add_argument("--show-ir", action="store_true")
    parser.add_argument("--cuda", action="store_true", help="check the torch.compile path instead of offline IR")
    parser.add_argument("--dump", type=Path, help="new artifact directory, required with --cuda")
    parser.add_argument("--mode", choices=("poly", "direct"), default="poly")
    parser.add_argument("--bench", type=int, default=0, help="alternating rounds of CUDA Graph timing")
    opts = parser.parse_args()
    default = defaults[opts.case]
    opts.shape = opts.shape or default
    if len(opts.shape) != len(default) or min(opts.shape) <= 0 or opts.bench < 0:
        parser.error("use positive M H or M N K and a nonnegative round count")
    if opts.mode == "direct" and (opts.case != "matmul" or not opts.cuda):
        parser.error("Direct example requires a single-kernel CUDA Matmul")
    if opts.cuda != bool(opts.dump) or (opts.bench and not opts.cuda):
        parser.error("use --cuda and --dump together for GPU execution and timing")
    if not Path("aic/backend.py").is_file():
        parser.error("run from the AIC repository root")
    sys.path.insert(0, str(Path.cwd()))
    if opts.cuda:
        if not torch.cuda.is_available():
            parser.error("no CUDA device")
        opts.dump.mkdir(parents=True, exist_ok=False)
        os.environ.update(AIC_TARGET="cuda", AIC_COMPILE_MODE=opts.mode, AIC_DUMP_DIR=str(opts.dump),
                          AIC_DUMP_FX=str(opts.dump / "fx"), AIC_TILING_MODE="default")
        if opts.case == "matmul":
            os.environ.update(AIC_TF32="1", AIC_MM_COMPARE_TORCH="0")
        print(torch.__version__, torch.cuda.get_device_name(), torch.cuda.get_device_capability())
    fn, args = inputs(opts.case, opts.shape, "cuda" if opts.cuda else "cpu")
    if opts.cuda:
        source = run_cuda(opts, fn, args)
    else:
        from aic.importer import import_fx

        if opts.case == "rmsnorm":
            # CPU execution decomposes even the fused overload. Trace its schema without running it.
            graph = torch.fx.symbolic_trace(
                lambda x, w: torch.ops.aten._fused_rms_norm.default(x, [opts.shape[1]], w, 1e-6)[0])
        else:
            graph = make_fx(fn)(*args)
        source, _ = import_fx(graph, args, strided=True, compute_regions=os.getenv("AIC_COMPUTE_REGIONS") == "1")
        verify_ir(opts.case, source, opts.shape)
    if opts.show_ir:
        print(source)


if __name__ == "__main__":
    main()
