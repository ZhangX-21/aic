"""Verify builder intent, including invalid inputs that would print valid MLIR."""

import numpy as np
import pytest
from mlir import ir

from aic.core.dialects import arith, builtin, gpu, linalg, llvm, math, memref, nvgpu, nvvm, scf, tensor, vector
from aic.core.dtypes import float8_e4m3fn, float16, float32, float64, index, int1, int8, int16, int32, int64
from aic.core.ir.builder import NamedResults, OpBuilder, Value


def verify(b, args):
    with ir.Context():
        mod = ir.Module.parse(f"func.func @test({args}) {{\n" + "\n".join(b.lines) + "\nreturn\n}")
        assert mod.operation.verify()


def mma(b, shape):
    return nvvm.mma_sync(
        b, ["%a"] * 4, ["%b"] * 2, ["%c"] * 4, int32, int32, float32,
        "!llvm.struct<(f32, f32, f32, f32)>", shape, nvvm.MMALayout.ROW, nvvm.MMALayout.COL,
        a_ptx_type=nvvm.MMATypes.TF32, b_ptx_type=nvvm.MMATypes.TF32,
    )


@pytest.mark.parametrize("shape", [(16, 8), (16, 8, 8, 99), (16, 8, True), (16, 0, 8), (16, 8, 8.0)])
def test_invalid_mma_shape(shape):
    b = OpBuilder()
    with pytest.raises(ValueError, match="3 positive"):
        mma(b, shape)
    with pytest.raises(ValueError, match="3 positive"):
        nvgpu.mma_sync(b, "%a", "%b", "%c", int32, int32, float32, shape)
    assert not b.lines


def test_matrix_ranks():
    b = OpBuilder()
    with pytest.raises(ValueError, match="2 positive"):
        nvvm.movmatrix(b, "%a", (8, 8, 16), "b16")
    assert mma(b, (16, 8, 8)).ty == "!llvm.struct<(f32, f32, f32, f32)>"
    assert "shape = <m = 16, n = 8, k = 8>" in b.lines[0]
    verify(b, "%a:i32, %b:i32, %c:f32")


def test_launch_must_not_drop_return_value():
    b = OpBuilder()
    dims = ["%n"] * 3
    with pytest.raises(ValueError, match="gpu.launch"):
        gpu.launch(b, dims, dims, lambda _, args: args.thread_ids[0])
    assert not b.lines
    gpu.launch(b, dims, dims, lambda *_: None)
    verify(b, "%n:index")


@pytest.mark.parametrize("emit", [
    lambda b, x: arith.addf(b, x, x),
    lambda b, x: arith.cmpf(b, "oeq", "%y", x),
    lambda b, x: arith.truncf(b, x, float32, float16),
    lambda b, x: arith.select(b, "%p", "%y", x),
    lambda b, x: math.sqrt(b, x),
    lambda b, x: math.fma(b, "%y", "%z", x),
    lambda b, x: llvm.call(b, "@callee", [x], [float32]),
    lambda b, x: memref.store(b, x, ("%m", "memref<4xf32>"), ["%i"]),
    lambda b, x: tensor.extract(b, ("%t", "tensor<4xf32>"), [x]),
    lambda b, x: vector.from_elements(b, [x, x], "vector<2xf32>"),
    lambda b, x: scf.index_switch(b, x, [], [], lambda _: None),
])
def test_explicit_type_takes_precedence(emit):
    b, raw = OpBuilder(), OpBuilder()
    emit(b, Value("%x", int32))
    emit(raw, "%x")
    assert b.lines == raw.lines
    assert "%x" in "\n".join(b.lines)


def test_fill_uses_scalar_metadata():
    b = OpBuilder()
    out = ("%out", "tensor<2xf32>")
    with pytest.raises(TypeError, match="typed scalar"):
        linalg.fill(b, "%x", out)
    linalg.fill(b, Value("%x", int32), out)
    with pytest.raises(ir.MLIRError, match="fill value type"):
        verify(b, "%x:i32, %out:tensor<2xf32>")


def test_nvvm_preserves_explicit_type_spelling():
    b = OpBuilder()
    ty = "vector< 2xf32>"
    for fn in (nvvm.addf, nvvm.subf, nvvm.mulf):
        assert fn(b, "%x", "%y", ty).ty == ty
    assert nvvm.fma(b, "%x", "%y", "%z", "rn", ty).ty == ty
    nvvm.ex2(b, "%h", "vector<2x f16>")
    nvvm.prefetch_valid_addr(b, "L1", "%p", "!llvm.ptr< 1>")
    verify(b, "%x:vector<2xf32>, %y:vector<2xf32>, %z:vector<2xf32>, %h:vector<2xf16>, %p:!llvm.ptr<1>")


def test_typed_masks_and_results():
    b = OpBuilder()
    ty = "vector<4xf32>"
    x = Value("%x", ty)
    y = math.sqrt(b, x, ty)
    mask = arith.cmpf(b, "ogt", y, x, ty)
    assert mask.ty == "vector<4xi1>"
    z = arith.select(b, mask, x, y, ty, condition_ty=mask.ty)
    assert z.ty == ty
    s, c = math.sincos(b, z, ty)
    assert (s.ty, c.ty) == (ty, ty)
    verify(b, "%x:vector<4xf32>")


def test_memory_and_regions():
    b = OpBuilder()
    with pytest.raises(ValueError, match="alloca_scope"):
        memref.alloca_scope(b, lambda _: "%dropped")
    with pytest.raises(ValueError, match="indices"):
        memref.load(b, ("%m", "memref<4xf32>"), [])
    with pytest.raises(ValueError, match="expected 4"):
        vector.from_elements(b, ["%a"], "vector<4xi32>")
    assert not b.lines
    x = memref.load(b, ("%m", "memref<4xf32>"), ["%i"])
    y = scf.index_switch(b, "%i", [0], [lambda _: x], lambda _: x, [float32])
    z = memref.alloca_scope(b, lambda _: y, [float32])
    assert x.ty == y.ty == z.ty == float32
    verify(b, "%m:memref<4xf32>, %i:index")


def test_mask_does_not_discard_ops():
    b = OpBuilder()

    def two_ops(region):
        arith.addf(region, "%x", "%y")
        arith.subf(region, "%x", "%y")

    with pytest.raises(ValueError, match="one single-line"):
        vector.mask(b, "%p", "vector<4xi1>", two_ops)
    assert not b.lines


def test_invalid_ssa_bindings():
    b = OpBuilder()
    with pytest.raises(ValueError):
        b.create("invalid", results=-1)
    with pytest.raises(ValueError):
        NamedResults(b.lines, ["%a", "%a"])
    assert not b.lines


@pytest.mark.parametrize("attrs", [
    dict(max_threads=[]), dict(max_threads=(1, 2, 3, 4)), dict(cluster=(1, 2)),
    dict(min_blocks=0), dict(max_registers=True), dict(cluster=(1, 2, 3.5)),
])
def test_invalid_nvvm_attributes(attrs):
    with pytest.raises(ValueError):
        nvvm.kernel_attrs(**attrs)


def test_fragment_type_and_module_returns():
    b = OpBuilder()
    nvvm.mma_sync(b, [Value("%a", float32)], ["%b"], ["%c"], int32, int32, float32,
                  float32, (16, 8, 8), nvvm.MMALayout.ROW, nvvm.MMALayout.COL)
    with pytest.raises(ir.MLIRError, match="%a"):
        verify(b, "%a:f32, %b:i32, %c:f32")
    b = OpBuilder()
    with pytest.raises(ValueError, match="gpu.module"):
        gpu.module(b, "m", lambda _: "%lost")
    with pytest.raises(ValueError, match="builtin.module"):
        builtin.module(b, lambda _: "%lost")
    assert not b.lines


def test_gpu_explicit_names_are_typed_and_reserved_in_nested_regions():
    b = OpBuilder()

    def kernel(region, x, bound):
        assert (x.ty, bound.ty) == (int32, index)
        scf.for_(region, bound, bound, bound, lambda inner, iv: None)
        return arith.addi(region, x, x)

    gpu.module(b, "m", lambda m: gpu.func(m, "k", [int32, index], kernel, [int32],
                                         argument_names=["%r1", "%arg1"]))
    text = "\n".join(b.lines)
    assert "%r2 = arith.addi %r1, %r1" in text
    assert "scf.for %arg2 =" in text
    with ir.Context():
        assert ir.Module.parse(text).operation.verify()


def test_typed_function_return_contracts():
    b = OpBuilder()
    llvm.func(b, "bad", [int32], float32, lambda _, x: x)
    with ir.Context(), pytest.raises(ir.MLIRError, match="expects different type"):
        ir.Module.parse("\n".join(b.lines))
    b = OpBuilder()
    gpu.module(b, "m", lambda r: gpu.func(r, "bad", [int32], lambda _, x: x, [float32],
                                          argument_names=[Value("%x", float32)]))
    assert "%x: i32" in "\n".join(b.lines)
    with ir.Context(), pytest.raises(ir.MLIRError, match="expects different type"):
        ir.Module.parse("\n".join(b.lines))
    b = OpBuilder()
    llvm.func(b, "identity", [int32], int32, lambda _, x: x)
    with ir.Context():
        assert ir.Module.parse("\n".join(b.lines)).operation.verify()


@pytest.mark.parametrize("emit", [
    lambda b, x: arith.addf(b, x, x, int32),
    lambda b, x: arith.negf(b, "%v", "vector<4xi32>"),
    lambda b, x: arith.cmpf(b, "oeq", x, x, int32),
    lambda b, x: arith.sitofp(b, x, int32, int64),
    lambda b, x: arith.extui(b, "%i", index, int64),
    lambda b, x: arith.index_cast(b, x, int32, int64),
    lambda b, x: nvvm.addf(b, x, x, int32),
    lambda b, x: nvvm.divf(b, "%h", "%h", float16),
    lambda b, x: math.exp(b, x, int32),
    lambda b, x: math.ctpop(b, "%f", float32),
    lambda b, x: math.fpowi(b, "%f", "%f", float32, float32),
])
def test_invalid_instruction_type_reaches_mlir(emit):
    b = OpBuilder()
    emit(b, Value("%x", int32))
    with pytest.raises(ir.MLIRError, match="(arith|math|nvvm)[.]"):
        verify(b, "%x:i32, %v:vector<4xi32>, %i:index, %f:f32, %h:f16")


@pytest.mark.parametrize("ty,mask", [(float32, int1), ("vector<4xf32>", "vector<4xi1>")])
def test_classification_masks(ty, mask):
    b = OpBuilder()
    x = arith.addf(b, "%v", "%v", ty)
    for classify in (math.isfinite, math.isinf, math.isnan, math.isnormal):
        cond = classify(b, x, ty)
        assert cond.ty == mask
        arith.select(b, cond, x, x, ty, condition_ty=None if mask == int1 else mask)
    verify(b, f"%v: {ty}")


@pytest.mark.parametrize("op,src,dst", [
    (arith.extsi, int32, int8),
    (arith.truncf, "vector<4xf16>", "vector<4xf32>"),
    (arith.convertf, float32, float32),
    (arith.bitcast, float32, int16),
])
def test_invalid_cast_widths(op, src, dst):
    b = OpBuilder()
    assert op(b, Value("%x", src), src, dst).ty == dst
    with pytest.raises(ir.MLIRError, match="arith[.]" + op.__name__):
        verify(b, f"%x: {src}")


def test_cast_widths_and_extended_mask():
    b = OpBuilder()
    arith.addui_extended(b, "%v", "%v", "vector<2xi16>", int1)
    with pytest.raises(ir.MLIRError, match="arith.addui_extended"):
        verify(b, "%v: vector<2xi16>")
    b = OpBuilder()
    result, carry = arith.addui_extended(b, "%v", "%v", "vector<2xi16>", "vector<2xi1>")
    assert carry.ty == "vector<2xi1>"
    half = arith.bitcast(b, result, result.ty, "vector<2xf16>")
    wide = arith.extf(b, half, half.ty, "vector<2xf32>")
    arith.truncf(b, wide, wide.ty, "vector<2xbf16>")
    verify(b, "%v: vector<2xi16>")


@pytest.mark.parametrize("ty,literal,attr", [
    ("vector<[4]xf32>", "dense<1.0>", "dense<1.0>"),
    ("vector<[4]xf32>", 1.0, "dense<1.0>"),
    (float32, np.float32(1.25), "1.25"),
    (int32, np.int32(1), "1"),
    ("vector<4xi32>", 1, "dense<1>"),
    ("tensor<2x3xf32>", 1.5, "dense<1.5>"),
    ("vector<2xi32>", "dense<[1, 2]>", "dense<[1, 2]>"),
])
def test_shaped_constant(ty, literal, attr):
    b = OpBuilder()
    assert arith.const(b, literal, ty).ty == ty
    assert b.lines == [f"%r1 = arith.constant {attr} : {ty}"]
    verify(b, "")


@pytest.mark.parametrize("ty,literal", [
    ("tensor<?xi32>", 1), ("vector<4xi32>", "1"),
])
def test_invalid_shaped_constant(ty, literal):
    b = OpBuilder()
    arith.const(b, literal, ty)
    with pytest.raises(ir.MLIRError, match="(integer|elements) literal"):
        verify(b, "")


def test_explicit_types_and_scalar_select():
    b = OpBuilder()
    ty = "vector<4xf32>"
    x = Value("%x", "vector<4x f32>")
    y = arith.addf(b, x, x, ty)
    assert y.ty == ty
    assert arith.select(b, "%p", x, y, ty, condition_ty=int1).ty == ty
    mask = arith.cmpf(b, "oeq", x, y, x.ty)
    assert mask.ty == "vector<4x i1>"
    verify(b, "%x:vector<4x f32>, %p:i1")


def test_splat_never_truncates_real_to_integer():
    b = OpBuilder()
    with pytest.raises(TypeError, match="integer literal"):
        arith.const(b, 1.5, "vector<4xi32>")
    assert not b.lines


@pytest.mark.parametrize("op,src,dst", [
    (arith.extf, "vector<2xf16>", "vector<4xf32>"),
    (arith.extui, "vector<2xi8>", "vector<[2]xi16>"),
    (arith.trunci, "tensor<2x2xi32>", "tensor<4xi16>"),
    (arith.bitcast, "vector<2xf32>", "tensor<2xi32>"),
    (arith.index_cast, index, "tensor<i32>"),
    (arith.index_castui, "memref<2xindex>", "memref<3xi32>"),
])
def test_incompatible_cast_shapes(op, src, dst):
    b = OpBuilder()
    assert op(b, Value("%x", src), src, dst).ty == dst
    with pytest.raises(ir.MLIRError, match="arith[.]" + op.__name__):
        verify(b, f"%x: {src}")


def test_dynamic_tensor_cast():
    b = OpBuilder()
    arith.extf(b, "%v", "tensor<?x2xf16>", "tensor<?x2xf32>")
    verify(b, "%v: tensor<?x2xf16>")


def test_llvm_arithmetic_in_function_body():
    for body in (lambda r, x: llvm.add(r, x, x, int32), lambda r, x: llvm.fadd(r, x, x)):
        b = OpBuilder()
        llvm.func(b, "bad", [float32], int32, body)
        with ir.Context(), pytest.raises(ir.MLIRError, match="expects different type"):
            ir.Module.parse("\n".join(b.lines))


@pytest.mark.parametrize("op,ty", [
    (llvm.add, float32), (llvm.mul, index), (llvm.shl, "tensor<2xi32>"),
    (llvm.fadd, int32), (llvm.fdiv, "vector<2x2xf32>"), (llvm.frem, float8_e4m3fn),
])
def test_llvm_arithmetic_type_family(op, ty):
    b = OpBuilder()
    assert op(b, "%x", "%y", ty).ty == ty
    with pytest.raises(ir.MLIRError, match="llvm[.]" + op.__name__):
        verify(b, f"%x: {ty}, %y: {ty}")


def test_llvm_arithmetic_and_mask_results():
    b = OpBuilder()
    ty = "vector<2xf32>"
    x = llvm.fadd(b, "%x", "%y", ty)
    y = llvm.fneg(b, x, ty)
    mask = llvm.fcmp(b, "olt", x, y, ty)
    assert mask.ty == "vector<2xi1>"
    assert llvm.select(b, mask, x, y, ty, mask.ty).ty == x.ty == y.ty == ty
    i = llvm.add(b, "%i", "%i")
    assert llvm.icmp(b, "eq", i, "%i").ty == int1
    assert llvm.icmp(b, "eq", "%p", "%p", "!llvm.ptr").ty == int1
    verify(b, f"%x: {ty}, %y: {ty}, %i: i32, %p: !llvm.ptr")


def test_llvm_typed_operands_and_result_chaining():
    b = OpBuilder()
    x = Value("%x", float32)
    with pytest.raises(TypeError, match="llvm.select"):
        llvm.select(b, "%c", x, x, float32, "vector<2xi1>")
    assert not b.lines
    for emit in (lambda r: llvm.freeze(r, x, int32), lambda r: llvm.fpext(r, x, float16, float64)):
        bad = OpBuilder()
        emit(bad)
        with pytest.raises(ir.MLIRError, match="%x.*expects different type"):
            verify(bad, "%c:vector<2xi1>, %x:f32")
    frozen = llvm.freeze(b, x, float32)
    assert frozen.ty == float32
    assert llvm.fpext(b, frozen, frozen.ty, float64).ty == float64
    verify(b, "%x: f32")


@pytest.mark.parametrize("op,src,dst", [
    (arith.scaling_extf, "vector<4xf8E4M3FN>", "vector<4xf32>"),
    (arith.scaling_truncf, "vector<4xf32>", "vector<4xf8E4M3FN>"),
])
def test_scaling_cast_rejects_mismatched_scale_shape(op, src, dst):
    b = OpBuilder()
    op(b, "%x", "%scale", src, "vector<2xf8E8M0FNU>", dst)
    with pytest.raises(ir.MLIRError, match="arith[.]" + op.__name__):
        verify(b, f"%x:{src}, %scale:vector<2xf8E8M0FNU>")


def test_integer_type_inference_and_noop_cast():
    b = OpBuilder()
    x = arith.cast(b, "%x", int32, src=int32)
    assert x.ty == int32 and x == "%x" and not b.lines
    assert arith.addi(b, 1, x).ty == int32
    wide = arith.cast(b, x, int64)
    assert wide.ty == int64 and "arith.extui" in b.lines[-1]
    assert arith.cast(b, wide, int32).ty == int32 and "arith.trunci" in b.lines[-1]
    assert arith.addi(b, Value("%x", int64), 2, int32).ty == int32
    verify(b, "%x:i32")


@pytest.mark.parametrize("container", ["tensor", "vector"])
def test_spaced_splat_and_implicit_literal(container):
    b = OpBuilder()
    ty = f"{container} <4xi32>"
    x = arith.const(b, 1, ty)
    y = arith.addi(b, x, 2)
    assert y.ty == ty
    assert f"dense<1> : {ty}" in b.lines[0] and f"dense<2> : {ty}" in b.lines[1]
    verify(b, "")


def test_spaced_allocation_types():
    b = OpBuilder()
    for alloc in (memref.alloc, memref.alloca, gpu.alloc):
        alloc(b, "memref <?xf32>", ["%n"])
    memref.realloc(b, ("%buf", "memref<4xf32>"), "memref <8xf32>")
    tensor.empty(b, "tensor <4xf32>")
    verify(b, "%n: index, %buf: memref<4xf32>")


def test_outerproduct_type_used_by_next_op():
    b = OpBuilder()
    result = vector.outerproduct(b, "%x", "%y", "vector<2xf32>", "vector <4xf32>")
    assert result.ty == "vector<2x4xf32>"
    vector.bitcast(b, result, result.ty, "vector<2x4xi32>")
    verify(b, "%x: vector<2xf32>, %y: vector<4xf32>")
