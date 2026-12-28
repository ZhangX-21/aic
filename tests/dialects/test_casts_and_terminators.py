"""LLVM cast legality and direct terminator contracts."""

import pytest
from mlir import ir

from aic.core.dialects import gpu, linalg, llvm, memref, scf, vector
from aic.core.dtypes import bfloat16, float16, float32, float64, index, int8, int16, int32, int64
from aic.core.ir.builder import OpBuilder, Value


@pytest.mark.parametrize("op,src,dst", [
    (llvm.trunc, int64, int32),
    (llvm.zext, "vector<2xi8>", "vector<2xi16>"),
    (llvm.sext, int8, int32),
    (llvm.fptrunc, float64, float32),
    (llvm.fpext, float16, float32),
    (llvm.fptosi, float32, int16),
    (llvm.fptoui, float64, int32),
    (llvm.sitofp, int32, float32),
    (llvm.uitofp, int8, float16),
    (llvm.bitcast, int32, "vector<2xbf16>"),
    (llvm.bitcast, "vector<4xi32>", "vector<2xi64>"),
    (llvm.bitcast, "vector<[4]xi16>", "vector<[2]xi32>"),
    (llvm.addrspacecast, "!llvm.ptr<3>", "!llvm.ptr"),
    (llvm.ptrtoint, "!llvm.ptr<3>", int32),
    (llvm.ptrtoaddr, "!llvm.ptr", int64),
    (llvm.inttoptr, int64, "!llvm.ptr<1>"),
])
def test_valid_cast(op, src, dst):
    b = OpBuilder()

    def body(region, arg):
        result = op(region, arg, src, dst)
        assert result.ty == dst
        return result

    llvm.func(b, "cast", [src], dst, body)
    with ir.Context():
        assert ir.Module.parse("\n".join(b.lines)).operation.verify()


@pytest.mark.parametrize("op,src,dst", [
    (llvm.trunc, int32, int64),
    (llvm.trunc, int32, int32),
    (llvm.sext, int64, int32),
    (llvm.zext, int8, float32),
    (llvm.fptrunc, float16, float32),
    (llvm.fpext, bfloat16, float16),
    (llvm.fptosi, int32, int16),
    (llvm.fptoui, float32, index),
    (llvm.sitofp, int32, int64),
    (llvm.uitofp, float32, float64),
    (llvm.bitcast, "vector<2xi16>", int64),
    (llvm.bitcast, "vector<[2]xi16>", int32),
    (llvm.bitcast, "!llvm.ptr", "!llvm.ptr<3>"),
    (llvm.bitcast, "!llvm.ptr", int64),
    (llvm.addrspacecast, "!llvm.ptr<0>", "!llvm.ptr"),
    (llvm.addrspacecast, int32, "!llvm.ptr"),
    (llvm.ptrtoint, "!llvm.ptr", float32),
    (llvm.ptrtoaddr, int64, int64),
    (llvm.inttoptr, int32, int64),
    (llvm.trunc, "vector<2xi64>", "vector<4xi32>"),
    (llvm.zext, int8, "vector<1xi32>"),
    (llvm.fpext, "vector<2xf16>", "vector<[2]xf32>"),
])
def test_invalid_cast_before_emission(op, src, dst):
    b = OpBuilder()
    with pytest.raises(TypeError, match="llvm"):
        op(b, Value("%x", src), src, dst)
    assert not b.lines


@pytest.mark.parametrize("emit", [
    lambda b, x: llvm.return_(b, x, int32),
    lambda b, x: llvm.resume(b, x, int32),
    lambda b, x: llvm.br(b, "^bb", [(x, int32)]),
    lambda b, x: llvm.cond_br(b, x, "^a", "^b"),
    lambda b, x: llvm.switch(b, x, int32, "^a"),
    lambda b, x: llvm.indirectbr(b, x),
    lambda b, x: llvm.invoke(b, "@f", [], [], "^a", "^b", unwind_operands=[(x, int32)]),
    lambda b, x: gpu.return_(b, [(x, int32)]),
    lambda b, x: gpu.yield_(b, [(x, int32)]),
    lambda b, x: scf.yield_(b, [("%first", float32), (x, int32)]),
    lambda b, x: scf.condition(b, x),
    lambda b, x: scf.condition(b, "%c", [(x, int32)]),
    lambda b, x: scf.reduce_return(b, x, int32),
    lambda b, x: scf.reduce(b, [(x, int32)], [lambda _, lhs, rhs: lhs]),
    lambda b, x: memref.alloca_scope_return(b, [(x, int32)]),
    lambda b, x: memref.atomic_yield(b, (x, int32)),
    lambda b, x: vector.yield_(b, [(x, int32)]),
])
def test_direct_terminator_explicit_signature(emit):
    b, raw = OpBuilder(), OpBuilder()
    emit(b, Value("%x", float32))
    emit(raw, "%x")
    assert b.lines == raw.lines
    assert "%x" in "\n".join(b.lines)


def test_return_inference_and_explicit_raw_names():
    b = OpBuilder()
    with pytest.raises(ValueError, match="llvm.return"):
        llvm.return_(b, ty=int32)
    with pytest.raises(TypeError, match="llvm.return"):
        llvm.return_(b, "%x")
    with pytest.raises(TypeError, match="linalg.yield"):
        linalg.yield_(b, ["%x"])
    assert not b.lines
    llvm.return_(b)
    llvm.return_(b, Value("%x", float32))
    llvm.return_(b, "%y", int32)
    assert b.lines == ["llvm.return", "llvm.return %x : f32", "llvm.return %y : i32"]


@pytest.mark.parametrize("emit,op", [
    (gpu.return_, "gpu.return"), (gpu.yield_, "gpu.yield"), (scf.yield_, "scf.yield"),
    (memref.alloca_scope_return, "memref.alloca_scope.return"), (vector.yield_, "vector.yield"),
])
def test_direct_terminator_order_and_empty_list(emit, op):
    b = OpBuilder()
    emit(b)
    emit(b, iter([(Value("%second", int32), int32), ("%first", float32)]))
    assert b.lines == [op, f"{op} %second, %first : i32, f32"]
