"""Builder contracts that cannot be recovered after textual IR emission."""

import pytest
from mlir import ir

from aic.core.codegen.builder import CodegenBuilder
from aic.core.dialects import arith, gpu, llvm, scf
from aic.core.dtypes import float32, int1, int32
from aic.core.ir.builder import OpBuilder, Value
from scripts.probe_dialects import verify as verify_lines


def verify(text):
    with ir.Context():
        module = ir.Module.parse(text)
        assert module.operation.verify()


@pytest.mark.parametrize("types,returned", [
    ([], ("%x",)), ([int32], ()), ([int32], ("%x", "%y")), ([int32, int32], ("%x",)),
])
def test_branch_arity_and_recovery(types, returned):
    b = CodegenBuilder([int1, int32, int32])
    cond, x, y = b.args
    with pytest.raises(ValueError, match="scf.yield"):
        b.if_(cond, lambda: returned, lambda: returned, types)
    assert not b.lines
    result = b.if_(cond, lambda: x, lambda: y, [int32])
    assert result.ty == int32
    assert "scf.yield %arg2 : i32" in b.lines[1]
    assert "scf.yield %arg3 : i32" in b.lines[3]
    verify("func.func @f(%arg1:i1,%arg2:i32,%arg3:i32)->i32 {\n"
           + "\n".join(b.body_lines()) + f"\nreturn {result}: i32\n}}")


def test_branch_type_and_missing_else():
    b = CodegenBuilder([int1, int32])
    cond, x = b.args
    b.if_(cond, lambda: x, lambda: cond, [int32])
    with ir.Context(), pytest.raises(ir.MLIRError, match="expects different type"):
        verify_lines(b.lines, {cond: int1, x: int32})
    b = CodegenBuilder([int1, int32])
    cond, x = b.args
    with pytest.raises(ValueError, match="else"):
        b.if_(cond, lambda: x, result_types=[int32])
    assert not b.lines


def test_loop_terminators():
    b = OpBuilder()
    with pytest.raises(ValueError, match="scf.yield"):
        scf.for_(b, "%lo", "%hi", "%step", lambda _, i: i)
    with pytest.raises(ValueError, match="scf.condition"):
        scf.while_(b, [], lambda _: ("%c", "%x"), lambda _: None, [])
    with pytest.raises(ValueError, match="scf.reduce"):
        scf.parallel(b, ["%lo"], ["%hi"], ["%step"], lambda _, i: i)
    assert not b.lines


def test_while_distinct_signatures():
    b = OpBuilder()
    r = scf.while_(b, [("%x", int32)], lambda _, x: ("%c", "%y"), lambda _, y: "%x", [float32])
    verify("func.func @f(%c:i1, %x:i32, %y:f32)->f32 {\n" + "\n".join(b.lines)
           + f"\nreturn {r}: f32\n}}")


@pytest.mark.parametrize("count", [0, 2])
def test_switch_body_count(count):
    b = OpBuilder()
    with pytest.raises(ValueError, match="one body per case"):
        scf.index_switch(b, "%i", [0], [lambda _: "%x"] * count, lambda _: "%z", [int32])
    assert not b.lines


def test_switch_default():
    b = OpBuilder()
    r = scf.index_switch(b, "%i", [0, 2], [lambda _: "%x", lambda _: "%y"], lambda _: "%z", [int32])
    assert [line.strip() for line in b.lines if "yield" in line] == [
        f"scf.yield %{v} : i32" for v in "xyz"]
    verify("func.func @f(%i:index,%x:i32,%y:i32,%z:i32)->i32 {\n"
           + "\n".join(b.lines) + f"\nreturn {r}: i32\n}}")


@pytest.mark.parametrize("attrs", [[], [None], [None] * 3])
def test_gpu_signature_rejected_before_body(attrs):
    b = OpBuilder()
    with pytest.raises(ValueError, match="attribute entry"):
        gpu.func(b, "k", [int32, int32], lambda *_: pytest.fail("body ran"), argument_attrs=attrs)
    assert not b.lines


@pytest.mark.parametrize("attrs", [None, [None, None]])
def test_unused_gpu_parameters_retained(attrs):
    b = OpBuilder()
    gpu.module(b, "kernels", lambda m: gpu.func(m, "k", [int32, float32], lambda *_: None,
                                               kernel=True, argument_attrs=attrs))
    text = "\n".join(b.lines)
    assert "@k(%arg1: i32, %arg2: f32)" in text
    verify(text)


def test_gpu_returns_and_dimensionality():
    b = OpBuilder()
    with pytest.raises(ValueError, match="gpu.return"):
        gpu.func(b, "f", [int32], lambda _, x: x)
    with pytest.raises(ValueError, match="gpu.yield"):
        gpu.warp_execute_on_lane_0(b, "%lane", 32, lambda _: "%x")
    with pytest.raises(ValueError, match="grid"):
        gpu.launch(b, ["%n"] * 4, ["%n"] * 3, lambda *_: None)
    with pytest.raises(ValueError, match="cluster"):
        gpu.launch_func(b, "@m::@k", ["%n"] * 3, ["%n"] * 3, cluster=[])
    assert not b.lines


@pytest.mark.parametrize("ty", ["vector<4xi32>", "tensor<2x4xi16>"])
def test_integer_splat(ty):
    b = CodegenBuilder([ty])
    x, = b.args
    r = arith.addi(b, 1, arith.addi(b, x, 1))
    assert r.ty == ty
    text = "\n".join(b.body_lines())
    assert text.count(f"arith.constant dense<1> : {ty}") == 1
    verify(f"func.func @f(%arg1:{ty})->{ty} {{\n{text}\nreturn {r}: {ty}\n}}")


@pytest.mark.parametrize("ty", ["tensor<?xi32>", "vector<4xf32>"])
def test_unsupported_splat(ty):
    b = OpBuilder()
    arith.addi(b, Value("%x", ty), 1)
    with ir.Context(), pytest.raises(ir.MLIRError, match="arith.addi|elements literal type"):
        verify_lines(b.lines, {"%x": ty})


def test_llvm_return_preserves_exact_signature():
    b = OpBuilder()
    with pytest.raises(ValueError, match="llvm.return"):
        llvm.func(b, "bad", [int32, int32], int32, lambda _, x, y: (x, y))
    with pytest.raises(ValueError, match="llvm.return"):
        llvm.func(b, "missing", [], int32, lambda _: None)
    llvm.func(b, "identity", [int32], int32, lambda _, x: x)
    llvm.func(b, "noop", [], body=lambda _: None)
    verify("\n".join(b.lines))


def test_typed_predicates_and_gpu_reduction():
    b = OpBuilder()
    flag = Value("%flag", int32)
    for emit in (lambda r: scf.if_(r, flag, lambda _: None),
                 lambda r: scf.while_(r, [], lambda _: flag, lambda _: None, [])):
        bad = OpBuilder()
        emit(bad)
        with ir.Context(), pytest.raises(ir.MLIRError, match="%flag"):
            verify_lines(bad.lines, {"%flag": int32})
    with pytest.raises(ValueError, match="gpu.yield"):
        gpu.all_reduce(b, "%x", body=lambda _, x, y: (x, y))
    assert not b.lines
