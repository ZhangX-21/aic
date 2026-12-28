"""Extract and optionally fuse a GPU graph before either Direct or Poly mapping."""

import os

import torch
from mlir import ir
from mlir.passmanager import PassManager

from aic.core import dtypes
from aic.core.linalg import Program, extract

TORCH_DTYPE = {
    dtypes.float32: torch.float32,
    dtypes.bfloat16: torch.bfloat16,
    dtypes.float16: torch.float16,
    dtypes.int8: torch.int8,
    dtypes.int16: torch.int16,
    dtypes.int32: torch.int32,
    dtypes.int64: torch.int64,
    dtypes.int1: torch.bool,
    dtypes.float8_e4m3fn: torch.float8_e4m3fn,
}


def mlir_preprocess(mod):
    """Optional GPU preprocessing. It may merge templates and invalidates the import trace."""
    if os.getenv("AIC_MLIR_PRE") == "1":
        from mlir.dialects.func import FuncOp

        pipeline = f"builtin.module({FuncOp.OPERATION_NAME}(linalg-fuse-elementwise-ops,canonicalize))"
        PassManager.parse(pipeline).run(mod.operation)


def read_linalg(text: str, *, fuse_special=False, dump_dir=None, chip=None, trace=None, request=None) -> Program:
    """Generalize and extract once. No ISL dependence analysis or target mapping here."""
    if trace is not None:
        # Selection belongs to this read only. Edited IR cannot inherit a previous binding.
        trace.chains = []
        trace.candidates = ()
        trace.imported_group = None
        if not trace.current(text) or os.getenv("AIC_MLIR_PRE") == "1":
            trace = None
    with ir.Context() as ctx:
        if '"aic.compute"' in text:
            from aic.core.dialects.compute import register_dialect
            register_dialect(ctx)
        mod = ir.Module.parse(text)
        candidates = ()
        if (fuse_special and '"aic.compute"' in text and os.getenv("AIC_FUSE", "1") == "1"
                and os.getenv("AIC_MLIR_PRE") != "1"):
            from aic.fusion.driver import dump_selection, fuse_regions, group_operators

            candidates = fuse_regions(mod, chip=chip, trace=trace,
                                      special_enabled=os.getenv("AIC_COMPILE_MODE") != "poly", request=request)
            if candidates and dump_dir:
                dump_selection(mod, candidates, dump_dir)
        PassManager.parse("builtin.module(linalg-generalize-named-ops)").run(mod.operation)
        mlir_preprocess(mod)
        program = extract(mod)
        if candidates:
            program.groups = group_operators(program.groups, candidates)
        if trace is not None and len(program.groups) == 1 and trace.nodes:
            group = program.groups[0]
            # A local P0 candidate can be valid even when the caller has a different ABI.
            if not trace.chains or len(group.outputs) != 1 or trace.single_result_abi():
                trace.imported_group = group
        call = trace.closed_call() if trace is not None else None
        if call or (len(program.groups) == 1 and (candidates or trace is not None)):
            from aic.core.semantics import remember_selection

            remember_selection(program, imported=trace is not None and trace.imported_group is not None, call=call)
        return program
