"""MLIR lowering pipeline and in-process execution (CPU, via ExecutionEngine)."""

import ctypes
import os

import numpy as np

from mlir import ir
from mlir.execution_engine import ExecutionEngine
from mlir.passmanager import PassManager
from mlir.runtime import get_ranked_memref_descriptor

from aic.core.dtypes import float16, float32, int1, int8, int16, int32, int64

# runtime helper libs (printing etc.) are optional for M0
_RUNTIME_LIBS = [p for p in os.environ.get("AIC_MLIR_RUNTIME_LIBS", "").split(":") if p]

LOWER_TO_LLVM = (
    "builtin.module("
    "one-shot-bufferize{bufferize-function-boundaries},"
    "buffer-deallocation-pipeline,"
    "convert-linalg-to-loops,"
    "expand-strided-metadata,"
    "lower-affine,"
    "convert-scf-to-cf,"
    "convert-cf-to-llvm,"
    "convert-arith-to-llvm,"
    "convert-math-to-llvm,"
    "finalize-memref-to-llvm,"
    "convert-func-to-llvm,"
    "reconcile-unrealized-casts)"
)


class CompiledKernel:
    """Lower a selected MLIR module and bind its destination-passing ABI."""

    def __init__(self, mlir_text, out_shapes, dump_dir=None, *, out_dtypes=None):
        self.ctx = ir.Context()
        with self.ctx:
            module = ir.Module.parse(mlir_text)
            fn, = module.body.operations
            types = {float16: "float16", float32: "float32", int1: "bool", int8: "int8",
                     int16: "int16", int32: "int32", int64: "int64"}
            buffers = []
            for arg in fn.type.inputs:
                mr = ir.MemRefType(arg)
                dtype = types.get(str(mr.element_type))
                if dtype is None or any(n < 0 for n in mr.shape):
                    raise ValueError("unsupported CPU memref")
                buffers.append((tuple(mr.shape), np.dtype(dtype)))
            split = len(buffers) - len(out_shapes)
            self.inputs, self.outputs = buffers[:split], buffers[split:]
            if split < 0 or [tuple(s) for s in out_shapes] != [s for s, _ in self.outputs]:
                raise ValueError("CPU destination shape mismatch")
            if out_dtypes is not None:
                for i, (dt, (shape, ty)) in enumerate(zip(out_dtypes, self.outputs, strict=True)):
                    if np.dtype(dt) != ty and not (ty == np.int8 and np.dtype(dt) == np.uint8):
                        raise ValueError("CPU destination dtype mismatch")
                    self.outputs[i] = shape, np.dtype(dt)
            if dump_dir:
                open(os.path.join(dump_dir, "0_input.mlir"), "w").write(str(module))
            PassManager.parse(LOWER_TO_LLVM).run(module.operation)
            if dump_dir:
                open(os.path.join(dump_dir, "1_llvm.mlir"), "w").write(str(module))
            self.engine = ExecutionEngine(module, opt_level=3, shared_libs=_RUNTIME_LIBS)

    def __call__(self, *inputs):
        ins = []
        for x, (shape, ty) in zip(inputs, self.inputs, strict=True):
            if x.shape != shape or (x.dtype != ty and not (ty == np.int8 and x.dtype == np.uint8)):
                raise ValueError("CPU input ABI mismatch")
            ins.append(x if x.flags.c_contiguous else np.ascontiguousarray(x))
        outs = [np.zeros(s, dtype=dt) for s, dt in self.outputs]
        descs = [get_ranked_memref_descriptor(a) for a in ins + outs]
        ptrs = [ctypes.pointer(ctypes.pointer(d)) for d in descs]
        self.engine.invoke("main", *ptrs)
        return outs
