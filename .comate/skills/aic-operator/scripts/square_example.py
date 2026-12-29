"""Run in a fresh AIC process. Register a demo op locally and check its Linalg and optional CUDA path."""
import argparse
import os

import torch
from mlir import ir
from torch.fx.experimental.proxy_tensor import make_fx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true", help="also compile, execute and profile the CUDA Poly path")
    parser.add_argument("--show-ir", action="store_true", help="print imported Linalg")
    args = parser.parse_args()
    if args.cuda:
        if not torch.cuda.is_available():
            parser.error("--cuda requires a CUDA device")
        os.environ["AIC_TARGET"] = "cuda"
        os.environ["AIC_COMPILE_MODE"] = "poly"

    import aic
    from aic.core.dialects import arith
    from aic.importer import UnsupportedOp, import_fx
    from aic.importer.registry import lower

    @torch.library.custom_op("aic_example::square", mutates_args=())
    def square(x: torch.Tensor) -> torch.Tensor:
        return x * x

    @square.register_fake
    def fake_square(x):
        return torch.empty_like(x)

    @lower(torch.ops.aic_example.square.default, typed=False, body=True)
    def lower_square(region, x):
        return arith.mulf(region, x, x, x.ty)

    def run(x):
        return torch.ops.aic_example.square.default(x)

    x = torch.arange(-129, 129, dtype=torch.float32).reshape(2, 129)
    gm = make_fx(run)(x)
    assert any(n.target is torch.ops.aic_example.square.default for n in gm.graph.nodes)
    text, shapes = import_fx(gm, [x], strided=True)
    if args.show_ir:
        print(text)
    with ir.Context():
        module = ir.Module.parse(text)
        assert module.operation.verify()
    assert "linalg.generic" in text and "arith.mulf" in text
    assert len(shapes) == 1 and tuple(shapes[0]) == tuple(x.shape)
    half = x.half()
    try:
        import_fx(make_fx(run)(half), [half])
    except UnsupportedOp as exc:
        if "only float32" not in str(exc):
            raise
    else:
        raise AssertionError("FP16 must be rejected by the FP32-only lowering")
    print("OK: FX overload, verified FP32 Linalg, FP16 rejection")
    if not args.cuda:
        return

    compiled = torch.compile(run, backend=aic.aic_backend, fullgraph=True, dynamic=False)
    for sample in (x.cuda(), x.cuda().t()):
        expected = sample.square()
        compiled(sample)
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            result = compiled(sample)
            torch.cuda.synchronize()
        kernels = [e.key for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
        torch.testing.assert_close(result, expected, rtol=0, atol=0, check_stride=True)
        if not any(name.startswith("aic_") for name in kernels):
            raise AssertionError(f"No AIC kernel recorded: {kernels}")
        print(f"OK: {tuple(sample.shape)}, stride={sample.stride()}, CUDA kernels={kernels}")


if __name__ == "__main__":
    main()
