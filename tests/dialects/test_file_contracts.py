"""Exercise legal siblings and check diagnostics at the responsible stage."""

import ast
from enum import StrEnum
from pathlib import Path
import re

import pytest
from mlir import ir

from aic.core import dtypes
from aic.core.dialects import (
    affine_map as affine, arith, bufferization, builtin, compute, func, gpu, linalg,
    llvm, llvm_intrinsics as intr, math, memref, nvgpu, nvvm, nvvm_attrs, scf, tensor, vector,
)
from aic.core.dtypes import bfloat16, float8_e4m3fn, float8_e8m0fnu, float16, float32, index, int32, int64
from aic.core.ir.builder import OpBuilder, Value
from scripts.probe_dialects import translate, verify


def reject(fn, *args, **kwargs):
    b = OpBuilder()
    with pytest.raises((TypeError, ValueError)):
        fn(b, *args, **kwargs)
    assert not b.lines and not b.counts and b.fresh() == "%r1"


def valid(b, types=None, key=None):
    with ir.Context() as ctx:
        compute.register_dialect(ctx)
        verify(b.lines, types or {}, key)


def invalid(fn, *args, types=None, key=None, **kwargs):
    b = OpBuilder()
    fn(b, *args, **kwargs)
    pairs = dict(arg for arg in args if isinstance(arg, tuple))
    reason = {
        bufferization.to_tensor: "shapes do not match",
        bufferization.materialize_in_destination: "source/destination shapes|expected non-function type",
        compute.compute: "aic.compute",
        linalg.matmul: "linalg[.](batch_)?matmul",
        gpu.subgroup_reduce: "gpu.subgroup_reduce|reduction operation|expected attribute value",
        gpu.all_reduce: "reduction operation",
        memref.prefetch: "localityHint|expected attribute value",
        intr.fma: "llvm.intr.fma",
        nvvm.pmevent: "between 0 and 15|out of range",
    }.get(fn, fn.__name__)
    with pytest.raises(ir.MLIRError, match=reason):
        valid(b, {**pairs, **(types or {})}, key)


def test_scalar_dtype_references():
    """Keep scalar spellings in dtypes, including defaults and calls that generate IR."""
    root = Path(__file__).resolve().parents[2] / "aic"
    scalars = {v for k, v in vars(dtypes).items() if not k.startswith("_") and isinstance(v, str)}

    def arguments(tree, dialect):
        modules = {a.asname or a.name for n in ast.walk(tree)
                   if isinstance(n, ast.ImportFrom) and n.module == "aic.core.dialects" for a in n.names}
        for node in ast.walk(tree):
            if dialect and isinstance(node, ast.arguments):
                yield from node.defaults
                yield from node.kw_defaults
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id in modules:
                yield from node.args
                yield from (kw.value for kw in node.keywords)
            elif isinstance(fn, ast.Name) and fn.id in ("Value", "typed_results", "check_operands"):
                yield from node.args[-1:]

    literals = []
    for folder in ("core/dialects", "core/ir", "core/codegen", "core/nvgpu", "importer"):
        for path in (root / folder).rglob("*.py"):
            for arg in arguments(ast.parse(path.read_text()), folder == "core/dialects"):
                for item in arg.elts if isinstance(arg, (ast.Tuple, ast.List)) else (arg,):
                    if isinstance(item, ast.Constant) and item.value in scalars:
                        literals.append((str(path.relative_to(root)), item.lineno, item.value))
    assert not literals


def test_affine_dimensions():
    with ir.Context():
        ir.Attribute.parse(affine.affine_map(1, [affine.dim(0), affine.constant(-1)]))
        ir.Attribute.parse(affine.identity_map(0))
    with ir.Context():
        for refs in (["d1"], ["d0 + d2"], [affine.constant(1.5)]):
            with pytest.raises(ir.MLIRError, match="affine expression|undeclared identifier"):
                ir.Attribute.parse(affine.affine_map(1, refs))
    with pytest.raises(TypeError):
        affine.affine_map(1, "d0")


def test_tensor_dimensions():
    for size in (-1, True, "-1", 1.5, 2**63):
        with pytest.raises(ValueError):
            tensor.ranked_type([size], float32)
    for ty in ("tensor<-1xf32>", "tensor<4x-2xf32>", "tensor<?xf32>", "tensor<*xf32>"):
        reject(tensor.empty, ty)
    assert tensor.ranked_type(["?", 4], float32) == "tensor<?x4xf32>"
    b = OpBuilder()
    for shape in ([], [0], [2, 4]):
        tensor.empty(b, tensor.ranked_type(shape, float32))
    valid(b)


def test_buffer_boundaries():
    src, dst = ("%x", "tensor<4xf32>"), ("%y", "memref<4xf32>")
    invalid(bufferization.to_tensor, dst, "tensor<?xf32>")
    invalid(bufferization.to_tensor, dst, "tensor<2xf32>")
    invalid(bufferization.materialize_in_destination, src, ("%y", "memref<2xf32>"))
    invalid(bufferization.materialize_in_destination, src, ("%y", "memref<*x2xf32>"))
    b = OpBuilder()
    bufferization.to_tensor(b, dst, src[1])
    bufferization.materialize_in_destination(b, src, ("%z", "memref<?xf32>"))
    valid(b, {"%x": src[1], "%y": dst[1], "%z": "memref<?xf32>"})


def test_builtin_cast():
    operands = [("%x", int32)]
    for types in ([], [""], int32):
        reject(builtin.unrealized_conversion_cast, operands, types)
    b = OpBuilder()
    builtin.unrealized_conversion_cast(b, [], [int32])
    builtin.unrealized_conversion_cast(b, operands, [float32])
    valid(b, {"%x": int32})


def test_function_abi():
    for name in ("", "%", "x"):
        reject(func.func, "f", [(name, int32)], [])
    for name in ("%x: f32", "%1name"):
        b = OpBuilder()
        func.func(b, "f", [(name, int32)], [])
        with pytest.raises(ir.MLIRError, match="expected"):
            valid(b, key="func.func")
    b = OpBuilder()
    func.func(b, "f", [("%x", int32), ("%y", float32)], [], emit_c_interface=True)
    assert "(%x: i32, %y: f32)" in b.lines[0]
    valid(b, key="func.func")


def test_compute_outputs():
    args = ("elementwise", "fixture", [])
    reject(compute.compute, *args, [])
    for ty in (float32, "tensor<*xf32>"):
        invalid(compute.compute, *args, [("%x", ty)], types={"%x": ty}, key="compute.compute")
    ty = "tensor<4xf32>"
    reject(compute.compute, *args, [("%x", ty)], {"a-b": "x"})
    b = OpBuilder()
    compute.compute(b, *args, [("%x", ty)], {"axis": "0"})
    valid(b, {"%x": ty}, "compute.compute")


def test_matmul_dimensions():
    def args(a, b, c):
        return tuple(("%" + n, "tensor<" + t + "xf32>") for n, t in zip("abc", (a, b, c), strict=True))
    for shapes in [("2x3", "5x4", "2x4"), ("2x3", "3x4", "2x5"), ("2", "3x4", "2x4")]:
        invalid(linalg.matmul, *args(*shapes))
    invalid(linalg.matmul, *args("2x3x4", "3x4x5", "2x3x5"), batched=True)
    for shapes, batched in [(("2x3", "3x4", "2x4"), False), (("2x?", "3x4", "2x4"), False),
                            (("2x3x4", "2x4x5", "2x3x5"), True)]:
        b = OpBuilder()
        pairs = args(*shapes)
        linalg.matmul(b, *pairs, batched=batched)
        valid(b, dict(pairs))


def test_linalg_axes():
    invalid(linalg.transpose, ("%x", "tensor<2x3xf32>"), ("%y", "tensor<2x3xf32>"), [1, 0])
    b = OpBuilder()
    linalg.index(b, -1)
    assert "linalg.index -1" in b.lines[0]
    with pytest.raises(ValueError):
        linalg.iterator_types(1, [1])
    assert linalg.iterator_types(2, [1]) == ["parallel", "reduction"]
    b = OpBuilder()
    x, y = ("%x", "tensor<2x3xf32>"), ("%y", "tensor<3x2xf32>")
    linalg.transpose(b, x, y, (1, 0))
    valid(b, dict([x, y]))


def test_switch_labels():
    def forbidden(*_):
        pytest.fail("case arity error entered callback")
    reject(scf.index_switch, "%i", [1], [], forbidden)
    for label in (True, 1.5, 2**63, -(2**63)-1):
        b = OpBuilder()
        scf.index_switch(b, "%i", [label], [lambda _: None], lambda _: None)
        assert f"case {label}" in "\n".join(b.lines)
    b = OpBuilder()
    scf.index_switch(b, "%i", [1], [lambda r: None], lambda r: None)
    valid(b, {"%i": index})


def test_scalar_constants():
    reject(arith.const, 1.5, int32)
    reject(arith.const, 0.5, index)
    b = OpBuilder()
    arith.const(b, 1, int32)
    arith.const(b, 1.5, float32)
    arith.const(b, "0x3F800000", float32)
    valid(b)


@pytest.mark.parametrize("fn,args", [
    (math.exp, ("%x",)), (arith.addf, ("%x", "%x")), (llvm.fadd, ("%x", "%x")),
    (intr.fma, ("%x", "%x", "%x")),
])
def test_fastmath_flags(fn, args):
    for flag in ("bad_flag", "nnan,bad_flag", "", "nnan,"):
        invalid(fn, *args, fastmath=flag, types=dict.fromkeys(args, float32))
    b = OpBuilder()
    fn(b, *args, fastmath="nnan,ninf")
    valid(b, {"%x": float32})


def test_vector_step():
    for ty in ("vector<4xf32>", "vector<4xi1>", "vector<2x4xi32>", int32):
        invalid(vector.step, ty)
    b = OpBuilder()
    for ty in ("vector<4xindex>", "vector<4xi8>", "vector<[4]xi32>"):
        vector.step(b, ty)
    valid(b)


def test_prefetch_bounds():
    src = ("%x", "memref<4xf32>")
    for n in (-1, 4, True):
        invalid(memref.prefetch, src, ["%i"], locality_hint=n, types={"%i": index})
    # The grammar rejects a boolean. Integer immediate bounds are verified by LLVM.
    b = OpBuilder()
    intr.prefetch(b, "%p", hint=True)
    types = {"%p": "!llvm.ptr"}
    with pytest.raises(ir.MLIRError, match="expected attribute value"):
        valid(b, types)
    for field, upper in (("rw", 2), ("hint", 4), ("cache", 2)):
        for n in (-1, upper):
            b = OpBuilder()
            intr.prefetch(b, "%p", **{field: n})
            valid(b, types)
            error = translate(b.lines, types, "llvm_intrinsics.prefetch")
            assert f"immarg value {n}" in error and "out of range" in error
    b = OpBuilder()
    for n in (0, 3):
        memref.prefetch(b, src, ["%i"], locality_hint=n)
    valid(b, {"%x": src[1], "%i": index})
    b = OpBuilder()
    intr.prefetch(b, "%p", hint=0, rw=0, cache=0)
    intr.prefetch(b, "%p", hint=3, rw=1, cache=1)
    valid(b, types)
    assert not translate(b.lines, types, "llvm_intrinsics.prefetch")


def test_gpu_cluster_options():
    reject(gpu.subgroup_reduce, "add", "%x", cluster_stride=2)
    for opts in (dict(cluster_size=4, cluster_stride=3), dict(cluster_size=0),
                 dict(cluster_size=True), dict(result_type=int32)):
        invalid(gpu.subgroup_reduce, "add", "%x", **opts, types={"%x": float32})
    invalid(gpu.subgroup_reduce, "xor", "%x", types={"%x": float32})
    invalid(gpu.all_reduce, "%x", op="xor", types={"%x": float32})
    b = OpBuilder()
    gpu.subgroup_reduce(b, "add", "%x", cluster_size=4, cluster_stride=2)
    assert "cluster(size = 4, stride = 2)" in b.lines[0]
    valid(b, {"%x": float32})


def test_nvvm_event():
    for opts in ({}, dict(event_id=1, mask=1)):
        reject(nvvm.pmevent, **opts)
    for opts in (dict(event_id=-1), dict(event_id=16), dict(mask=65536)):
        invalid(nvvm.pmevent, **opts)
    b = OpBuilder()
    nvvm.pmevent(b, event_id=0)
    nvvm.pmevent(b, event_id=15)
    nvvm.pmevent(b, mask=65535)
    valid(b)


def test_nvgpu_conversion():
    invalid(nvgpu.extf, "%x", float16, float32, rnd="rz", types={"%x": float16})
    invalid(nvgpu.extf, "%x", float8_e8m0fnu, float16, types={"%x": float8_e8m0fnu})
    invalid(nvgpu.extf, "%x", float8_e4m3fn, bfloat16, relu=True, types={"%x": float8_e4m3fn})
    for opts in (dict(rnd="rs"), dict(rnd="rn", random_bits="%r"), dict(rnd="rp"), dict(sat="sat")):
        invalid(nvgpu.truncf, "%y", float32, float16, types={"%y": float32, "%r": int32}, **opts)
    b = OpBuilder()
    nvgpu.extf(b, "%x", float16, float32, rnd="rn")
    nvgpu.truncf(b, "%y", float32, float16, rnd="rs", random_bits="%r")
    valid(b, {"%x": float16, "%y": float32, "%r": int32})


def test_llvm_element_positions():
    ty = "vector<4xf32>"
    bad = Value("%i", float32)
    reject(llvm.extractelement, "%x", bad, ty, float32)
    reject(llvm.insertelement, "%x", "%y", bad, ty, float32)
    b = OpBuilder()
    x = llvm.extractelement(b, "%x", "%i", ty, int64)
    llvm.insertelement(b, "%x", x, "%i", ty, int64)
    valid(b, {"%x": ty, "%i": int64})


def test_nvvm_spellings():
    root = Path(__file__).resolve().parents[2]
    source = (root / "build/tools/mlir/include/mlir/Dialect/LLVMIR/NVVMOpsEnums.cpp.inc").read_text()
    classes = [cls for cls in vars(nvvm_attrs).values()
               if isinstance(cls, type) and cls is not StrEnum and issubclass(cls, StrEnum)]
    assert len(classes) == 23
    for cls in classes:
        name = "CTAGroupKind" if cls is nvvm_attrs.CTAGroup else cls.__name__
        body = source.split(f"symbolize{name}(::llvm::StringRef str) {{", 1)[1].split("}", 1)[0]
        assert set(re.findall(r'\.Case\("([^"]+)"', body)) == {x.value for x in cls}
