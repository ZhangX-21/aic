"""Cross-parameter contracts that single-operand mutation cannot exercise."""

import pytest
from mlir import ir

from aic.core.dialects import arith, gpu, llvm_intrinsics as intr, memref, scf, tensor, vector
from aic.core.dtypes import float32, index, int1, int32, int64
from aic.core.ir.builder import OpBuilder, Value
from scripts.probe_dialects import translate, verify


ROUND = [intr.lrint, intr.llrint, intr.lround, intr.llround]
CONSTRAINED = [getattr(intr, "experimental_constrained_" + fn.__name__) for fn in ROUND]
ALLOC = [memref.alloc, memref.alloca, gpu.alloc]


@pytest.mark.parametrize("fn", ROUND + CONSTRAINED)
@pytest.mark.parametrize("src,dst", [
    (float32, "vector<4xi32>"), ("vector<1xf32>", int32),
    ("vector<2xf32>", "vector<4xi32>"), ("vector<[4]xf32>", "vector<4xi32>"),
])
def test_round_shape_rejected(fn, src, dst):
    b = OpBuilder()
    with pytest.raises(TypeError):
        fn(b, Value("%x", src), src, dst)
    assert not b.lines


@pytest.mark.parametrize("fn", [intr.llround, *CONSTRAINED])
def test_round_scalar_only(fn):
    b = OpBuilder()
    with pytest.raises(TypeError, match="scalar"):
        fn(b, "%x", "vector<4xf32>", "vector<4xi32>")
    assert not b.lines


@pytest.mark.parametrize("fn", [intr.lrint, intr.llrint, intr.lround])
@pytest.mark.parametrize("src,dst", [
    ("vector<4xf32>", "vector<4xi64>"), ("vector<[2]xf64>", "vector<[2]xi32>"),
])
def test_round_vector_native(fn, src, dst):
    b = OpBuilder()
    assert fn(b, Value("%x", src), src, dst).ty == dst
    with ir.Context():
        assert verify(b.lines, {"%x": src}) == [dst]
    error = translate(b.lines, {"%x": src})
    assert not error, error


@pytest.mark.parametrize("fn", [intr.scmp, intr.ucmp])
@pytest.mark.parametrize("dst", [int32, "vector<4xi1>", "vector<8xi32>", "vector<[4]xi32>"])
def test_compare_result(fn, dst):
    b = OpBuilder()
    with pytest.raises(TypeError):
        fn(b, "%a", "%b", "vector<4xi16>", dst)
    assert not b.lines


@pytest.mark.parametrize("fn,exp", [
    (intr.powi, "vector<4xi32>"), (intr.experimental_constrained_powi, int64),
])
def test_power_exponent(fn, exp):
    b = OpBuilder()
    with pytest.raises(TypeError):
        fn(b, "%x", "%p", "vector<4xf32>", exp)
    assert not b.lines


@pytest.mark.parametrize("fn", ALLOC)
@pytest.mark.parametrize("ty,sizes,symbols", [
    ("memref<?xf32>", [], []),
    ("memref<4xf32>", ["%n"], []),
    ("memref<?x4x?xf32>", ["%n"], ["%s"]),
    ("memref<4xf32, 3>", [], ["%s"]),
    ("memref<?xf32, affine_map<(d0)[s0] -> (d0 + s0)>>", ["%n", "%s"], []),
    ("memref<?xf32, affine_map<(d0)[s0] -> (d0 + s0)>>", [], ["%n", "%s"]),
    ("memref<4xf32, strided<[?], offset: ?>>", [], ["%s"]),
])
def test_alloc_counts_are_independent(fn, ty, sizes, symbols):
    b = OpBuilder()
    with pytest.raises(ValueError):
        fn(b, ty, sizes, symbols)
    assert not b.lines


@pytest.mark.parametrize("fn", ALLOC)
@pytest.mark.parametrize("ty,sizes,symbols", [
    ("memref<?x4x?xvector<2xf32>>", ["%m", "%n"], []),
    ("memref<?xf32, affine_map<(d0)[s0] -> (d0 + s0)>, 3>", ["%n"], ["%s"]),
    ("memref<4xf32, strided<[?], offset: ?>>", [], ["%off", "%stride"]),
])
def test_dynamic_alloc(fn, ty, sizes, symbols):
    b = OpBuilder()
    assert fn(b, ty, iter(sizes), iter(symbols)).ty == ty
    line, = b.lines
    assert "(" + ", ".join(sizes) + ")" in line
    if symbols:
        assert "[" + ", ".join(symbols) + "]" in line
    with ir.Context():
        verify(b.lines, dict.fromkeys(sizes + symbols, index))


def test_realloc_dynamic_size():
    b = OpBuilder()
    for ty, size in [("memref<4xf32>", "%n"), ("memref<?xf32>", None)]:
        with pytest.raises(ValueError):
            memref.realloc(b, ("%m", "memref<2xf32>"), ty, size)
    assert not b.lines
    memref.realloc(b, ("%m", "memref<2xf32>"), "memref<?xf32>", "%n")
    with ir.Context():
        verify(b.lines, {"%m": "memref<2xf32>", "%n": index})


@pytest.mark.parametrize("kind", ["tensor", "memref"])
def test_expansion_positions(kind):
    b = OpBuilder()
    src, dst = f"{kind}<?xf32>", f"{kind}<?x2xf32>"

    def emit(sizes):
        if kind == "memref":
            return memref.expand_shape(b, ("%a", src), [[0, 1]], sizes, dst)
        return tensor.reshape(b, ("%a", src), [[0, 1]], dst, output_shape=sizes)

    for sizes in ([2, "%n"], ["%n", 3]):
        emit(sizes)
        with ir.Context(), pytest.raises(ir.MLIRError, match="expand_shape"):
            verify(b.lines, {"%a": src, "%n": index})
        b = OpBuilder()
    for sizes in (["%n"], ["%n", 2, 3]):
        with pytest.raises((TypeError, ValueError)):
            emit(sizes)
        assert not b.lines
    assert emit(["%n", 2]).ty == dst
    with ir.Context():
        verify(b.lines, {"%a": src, "%n": index})


@pytest.mark.parametrize("branch", ["then", "else", "loop"])
@pytest.mark.parametrize("bad", [[], [("%x", int32), ("%x", int32)]])
def test_incremental_yield_rolls_back(branch, bad):
    b = scf.RegionBuilder()
    arith.const(b, 0, int32)
    parent = b.lines
    if branch == "loop":
        b.begin_for("%out", "%iv", "%lo", "%hi", "%step", "%arg", "%x", int32)
    else:
        b.begin_if("%cond", ["%out"], [int32])
        if branch == "else":
            scf.yield_(b, [("%x", int32)])
            b.otherwise()
    with pytest.raises(ValueError, match="scf.yield"):
        scf.yield_(b, bad)
    assert b.lines is parent and len(parent) == 1 and not b.frames
    arith.const(b.bind("%out"), 1, int32)


@pytest.mark.parametrize("problem", ["missing", "missing_else", "duplicate", "trailing"])
def test_incremental_terminator(problem):
    b = scf.RegionBuilder()
    b.begin_if("%cond", ["%out"], [int32])
    with pytest.raises(ValueError):
        if problem != "missing":
            scf.yield_(b, [("%x", int32)])
        if problem == "duplicate":
            scf.yield_(b, [("%x", int32)])
        if problem == "trailing":
            arith.const(b, 1, int32)
        b.end()
    assert not b.lines and not b.frames


def test_nested_failure_restores_enclosing_branch():
    b = scf.RegionBuilder()
    b.begin_if("%cond")
    b.begin_if("%cond", ["%out"], [int32])
    with pytest.raises(ValueError, match="missing"):
        b.otherwise()
    arith.const(b.bind("%out"), 1, int32)
    b.end()
    with ir.Context():
        verify(b.lines, {"%cond": int1})


@pytest.mark.parametrize("branch", ["then", "else", "loop"])
def test_incremental_yield_type_verified_in_region(branch):
    b = scf.RegionBuilder()
    if branch == "loop":
        b.begin_for("%out", "%iv", "%lo", "%hi", "%step", "%arg", "%x", int32)
        scf.yield_(b, [("%y", float32)])
    else:
        b.begin_if("%cond", ["%out"], [int32])
        scf.yield_(b, [("%y", float32)] if branch == "then" else [("%x", int32)])
        b.otherwise()
        scf.yield_(b, [("%y", float32)] if branch == "else" else [("%x", int32)])
    b.end()
    with ir.Context(), pytest.raises(ir.MLIRError, match="scf[.](for|if)"):
        verify(b.lines, {"%lo": index, "%hi": index, "%step": index, "%cond": int1, "%x": int32, "%y": float32})


def test_direct_callback_terminator():
    b = OpBuilder()
    with pytest.raises(ValueError, match="scf.yield"):
        scf.if_(b, "%cond", lambda r: scf.yield_(r, [("%x", float32)]))
    assert not b.lines
    scf.if_(b, "%cond", lambda r: scf.yield_(r, [("%x", int32)]), lambda r: "%y", [int32])
    with ir.Context():
        verify(b.lines, {"%cond": int1, "%x": int32, "%y": int32})


@pytest.mark.parametrize("return_result", [True, False])
def test_vector_mask_uses_actual_signature(return_result):
    def body(r):
        result = vector.reduction(r, "add", "%v", "vector<4xf32>", float32)
        if return_result:
            return result

    b = OpBuilder()
    vector.mask(b, "%m", "vector<4xi1>", body, [int32])
    with ir.Context(), pytest.raises(ir.MLIRError, match="vector.mask"):
        verify(b.lines, {"%m": "vector<4xi1>", "%v": "vector<4xf32>"})
    b = OpBuilder()
    for types in [[], [float32, float32]]:
        with pytest.raises(ValueError, match="vector.mask"):
            vector.mask(b, "%m", "vector<4xi1>", body, types)
        assert not b.lines
    assert vector.mask(b, "%m", "vector<4xi1>", body, [float32]).ty == float32
    with ir.Context():
        verify(b.lines, {"%m": "vector<4xi1>", "%v": "vector<4xf32>"})


def test_single_pass_loop_initial_values():
    b = OpBuilder()
    initial = [("%x", int32)]
    x = scf.for_(b, "%i", "%n", "%s", lambda r, iv, carried: carried, iter(initial))
    assert x.ty == int32
    y = scf.while_(b, iter(initial), lambda r, v: ("%p", v), lambda r, v: v, [int32])
    assert y.ty == int32
    with ir.Context():
        verify(b.lines, {"%x": int32, "%i": index, "%n": index, "%s": index, "%p": int1})
