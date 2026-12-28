"""Choose the CPU lowering path before constructing the execution engine."""

from mlir import ir
from mlir.passmanager import PassManager

from aic.core.errors import PolyUnsupported
from .runtime import CompiledKernel


def poly_schedule(mlir_text, tile):
    """linalg-on-tensors text -> scf-on-memref text scheduled by isl."""
    import islpy as isl

    from aic.core.statement_lowering import resolve_views
    from aic.core.codegen.cpu.emit import emit_function
    from aic.sched.poly import build_schedule
    from aic.core.linalg import extract

    with ir.Context():
        mod = ir.Module.parse(mlir_text)
        PassManager.parse("builtin.module(linalg-generalize-named-ops)").run(mod.operation)
        prog = extract(mod)
        resolve_views(prog)
        sched = build_schedule(prog, tile)
        ast = isl.AstBuild.from_context(isl.Set("{ : }")).node_from_schedule(sched)
        return emit_function(prog, ast)


def compile_kernel(mlir_text, out_shapes, dump_dir=None, schedule="base", tile=32, *, out_dtypes=None):
    """A declined ISL mapping leaves the original MLIR available to the baseline."""
    if schedule == "poly":
        try:
            mlir_text = poly_schedule(mlir_text, tile)
        except PolyUnsupported as e:
            print(f"[aic] poly scheduling unsupported ({e}); using baseline")
    return CompiledKernel(mlir_text, out_shapes, dump_dir, out_dtypes=out_dtypes)


def compile_cpu(text, out_shapes, outputs, expected, *, dump_dir, schedule, tile):
    """Adapt the imported result types and PyTorch tensor arguments to the NumPy ABI."""
    import torch

    if len(outputs) != len(out_shapes) or any(dt in (torch.bfloat16, torch.float8_e4m3fn) for dt in outputs):
        return None
    if expected is not None and expected != outputs:
        return None
    kernel = compile_kernel(text, out_shapes, dump_dir=dump_dir, schedule=schedule, tile=tile,
                            out_dtypes=[str(dt).removeprefix("torch.") for dt in outputs])

    # aot_autograd boxes the returned callable itself, so take *args here.
    def run(*args):
        arrays = [a.detach().contiguous().numpy() for a in args]
        outs = kernel(*arrays)
        return [torch.from_numpy(o) for o in outs]

    return run
