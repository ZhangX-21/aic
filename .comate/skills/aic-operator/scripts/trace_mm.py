"""Run one torch.mm through the real AIC CUDA compiler and report the accepted path."""
import argparse
import os
from pathlib import Path
import sys
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("auto", "direct", "poly"), default="auto")
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--dump", type=Path, required=True, help="new directory for generated artifacts")
    args = parser.parse_args()
    if args.size < 1 or not Path("aic/backend.py").is_file():
        parser.error("Run from the AIC root with a positive size")
    args.dump.mkdir(parents=True, exist_ok=False)
    os.environ.update(AIC_TARGET="cuda", AIC_COMPILE_MODE=args.mode, AIC_DUMP_DIR=str(args.dump))
    sys.path.insert(0, str(Path.cwd()))
    import torch
    from torch.fx.experimental.proxy_tensor import make_fx

    from aic import backend
    from aic.core.codegen.nvgpu.matmul import compiler
    from aic.targets.nvgpu.matmul import dispatch, runtime

    torch.manual_seed(13)
    a, b = [torch.randn(args.size, args.size, device="cuda") for _ in range(2)]
    gm = make_fx(torch.mm)(a, b)
    print(gm.graph)
    lower = compiler.lower_schedule
    bind = runtime.bind_program
    contract = dispatch.emit_contraction
    accepted = []

    def report(problem, schedule, **options):
        impl, plan = lower(problem, schedule, **options)
        print("lowered", problem, schedule, impl.__name__, type(plan).__name__)
        return impl, plan

    def record(route, kernel):
        accepted.append(route)
        print("accepted", route, "grid", kernel.grid, "block", kernel.block, "smem", kernel.smem)

    def direct(program, target, dump_dir):
        run = bind(program, target, dump_dir)
        record("direct", program.product)
        print("target", target.chip, "workspace", program.workspace, "padding", bool(program.padding))
        return run

    def poly(*params, **kwargs):
        spec = contract(*params, **kwargs)
        record("poly", spec)
        print("zero_init", spec.zero_init, "epilogue", spec.epilogue)
        return spec

    with (patch.object(compiler, "lower_schedule", report),
          patch.object(dispatch, "lower_schedule", report),
          patch.object(runtime, "bind_program", direct),
          patch.object(dispatch, "emit_contraction", poly)):
        run = backend._compile(gm, [a, b])
    if run is None:
        raise SystemExit("AIC declined this graph. No generated kernel was executed.")
    out = run(a, b)[0]
    ref = (a.double() @ b.double()).float()
    if out.shape != ref.shape or out.dtype != ref.dtype or out.device != ref.device:
        raise SystemExit("Unexpected output contract")
    error = ((out - ref).norm() / ref.norm()).item()
    limit = 1e-3 if os.getenv("AIC_TF32") == "1" else 2e-5
    print("relative L2", error, "artifacts", sorted(p.name for p in args.dump.iterdir()))
    if not error < limit or not accepted or (args.mode != "auto" and args.mode not in accepted):
        raise SystemExit("Check the error or route. Expected a measured matmul backend.")


if __name__ == "__main__":
    main()
