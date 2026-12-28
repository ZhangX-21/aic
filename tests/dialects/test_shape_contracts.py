"""Cross-operand shape checks and SCF terminator ownership."""

import pytest
from mlir import ir

from aic.core.dialects import arith, scf, tensor, vector
from aic.core.dtypes import float32, index, int1, int32
from aic.core.ir.builder import NamedResults, OpBuilder, Value
from scripts.probe_dialects import verify


V = "vector<4xf32>"
M = "vector<4xi1>"
A = "vector<2x4xf32>"


def verified(b, types):
    with ir.Context():
        verify(b.lines, types)


@pytest.mark.parametrize("fn,src,dst", [
    (vector.broadcast, V, "vector<2x3xf32>"),
    (vector.broadcast, V, "vector<4xi32>"),
    (vector.broadcast, A, V),
    (vector.broadcast, "vector<[1]xf32>", V),
    (vector.shape_cast, V, "vector<2x3xf32>"),
    (vector.shape_cast, V, "vector<2x2xi32>"),
    (vector.shape_cast, V, "vector<2x[2]xf32>"),
    (vector.bitcast, V, "vector<4xi16>"),
    (vector.bitcast, V, "vector<2x4xi16>"),
    (vector.bitcast, A, "vector<4x2xi32>"),
    (vector.bitcast, "vector<f32>", "vector<i16>"),
])
def test_invalid_cast(fn, src, dst):
    b = OpBuilder()
    assert fn(b, Value("%x", src), src, dst).ty == dst
    with pytest.raises(ir.MLIRError, match="vector[.]" + fn.__name__):
        verified(b, {"%x": src})


@pytest.mark.parametrize("fn,src,dst", [
    (vector.broadcast, V, A),
    (vector.broadcast, "vector<1xf32>", "vector<2x[4]xf32>"),
    (vector.shape_cast, V, "vector<2x2xf32>"),
    (vector.shape_cast, "vector<[4]xf32>", "vector<2x[2]xf32>"),
    (vector.bitcast, V, "vector<8xi16>"),
    (vector.bitcast, A, "vector<2x8xi16>"),
    (vector.bitcast, "vector<f32>", "vector<i32>"),
])
def test_valid_cast(fn, src, dst):
    b = OpBuilder()
    assert fn(b, Value("%x", src), src, dst).ty == dst
    verified(b, {"%x": src})


@pytest.mark.parametrize("fn,args", [
    (vector.reduction, ("add", "%x", V, int32)),
    (vector.reduction, ("add", "%x", A, float32)),
    (vector.reduction, ("or", "%x", V, float32)),
    (vector.multi_reduction, ("add", "%x", "%acc", [1], A, V)),
    (vector.multi_reduction, ("add", "%x", "%acc", [0, 0], A, V)),
    (vector.multi_reduction, ("add", "%x", "%acc", [2], A, V)),
    (vector.scan, ("add", "%x", "%acc", 1, True, A, V)),
    (vector.scan, ("add", "%x", "%acc", -1, True, A, V)),
    (vector.outerproduct, ("%x", "%y", V, int32)),
    (vector.create_mask, ([], "vector<i1>")),
    (vector.create_mask, (["%n", "%p"], M)),
    (vector.constant_mask, ([2], "vector<[4]xi1>")),
    (vector.constant_mask, ([5], M)),
    (vector.constant_mask, ([1, 0], "vector<2x4xi1>")),
    (vector.constant_mask, ([1], V)),
])
def test_invalid_vector_signature(fn, args):
    b = OpBuilder()
    if fn is vector.create_mask:
        with pytest.raises(ValueError, match="sizes"):
            fn(b, *args)
        assert not b.lines
        return
    fn(b, *args)
    if fn is vector.reduction:
        inputs = {"%x": args[2]}
    elif fn is vector.outerproduct:
        inputs = {"%x": args[2], "%y": args[3]}
    elif fn is vector.constant_mask:
        inputs = {}
    else:
        inputs = {"%x": args[-2], "%acc": args[-1]}
    with pytest.raises(ir.MLIRError, match="vector[.]" + fn.__name__):
        verified(b, inputs)


def test_mask_constructors():
    b = OpBuilder()
    vector.create_mask(b, iter(["%n"]), "vector<i1>")
    vector.constant_mask(b, [4], "vector<[4]xi1>")
    verified(b, {"%n": index})


BASE = ("%base", "memref<4xf32>")
IDENTITY = "affine_map<(d0) -> (d0)>"
SCALAR = "affine_map<(d0) -> ()>"


@pytest.mark.parametrize("body,inputs,results,mask", [
    (lambda r: vector.reduction(r, "add", "%x", V, float32), {"%x": V}, [float32], M),
    (lambda r: vector.multi_reduction(r, "add", "%x", "%a", [0], A, V),
     {"%x": A, "%a": V}, [V], "vector<2x4xi1>"),
    (lambda r: vector.outerproduct(r, "%x", "%y", V, V),
     {"%x": V, "%y": V}, ["vector<4x4xf32>"], "vector<4x4xi1>"),
    (lambda r: vector.contract(r, "%x", "%y", "%a", V, V, float32, [IDENTITY, IDENTITY, SCALAR], ["reduction"]),
     {"%x": V, "%y": V, "%a": float32}, [float32], M),
    (lambda r: vector.transfer_read(r, BASE, ["%i"], "%pad", V),
     {"%base": BASE[1], "%i": index, "%pad": float32}, [V], M),
    (lambda r: vector.transfer_write(r, "%x", BASE, ["%i"], V),
     {"%x": V, "%base": BASE[1], "%i": index}, [], M),
    (lambda r: vector.transfer_read(r, ("%b", "memref<4x2xf32>"), ["%i", "%j"], "%pad", A,
                                    permutation_map="affine_map<(d0, d1) -> (d1, d0)>"),
     {"%b": "memref<4x2xf32>", "%i": index, "%j": index, "%pad": float32}, [A], "vector<4x2xi1>"),
])
def test_mask_uses_iteration_shape(body, inputs, results, mask):
    b = OpBuilder()
    for wrong in ("vector<2xi1>", "vector<[4]xi1>"):
        bad = OpBuilder()
        vector.mask(bad, "%m", wrong, body, results)
        with pytest.raises(ir.MLIRError, match="vector.mask"):
            verified(bad, {**inputs, "%m": wrong})
    vector.mask(b, "%m", mask, body, results)
    verified(b, {"%m": mask, **inputs})


def test_mask_rejects_double_mask_and_unsupported_passthru():
    b = OpBuilder()
    with pytest.raises(ValueError, match="vector.mask"):
        vector.mask(b, "%m", M, lambda r: vector.transfer_read(r, BASE, ["%i"], "%pad", V, "%n"), [V])
    with pytest.raises(ValueError, match="passthru"):
        vector.mask(b, "%m", M, lambda r: vector.reduction(r, "add", "%x", V, float32), [float32], "%p")
    assert not b.lines
    vector.mask(b, "%m", M, lambda r: vector.transfer_read(r, BASE, ["%i"], "%pad", V), [V], "%p")
    verified(b, {"%m": M, "%base": BASE[1], "%i": index, "%pad": float32, "%p": V})


def test_empty_requires_static_outer_shape():
    b = OpBuilder()
    for ty in ("tensor<?xf32>", "tensor<4x?xf32>", "tensor<*xf32>", "memref<4xf32>"):
        with pytest.raises((TypeError, ValueError), match="tensor.empty"):
            tensor.empty(b, ty)
        assert not b.lines
    for ty in ("tensor<f32>", "tensor<4xf32>", "tensor<0xvector<4xf32>>"):
        assert tensor.empty(b, ty).ty == ty
    verified(b, {})


@pytest.mark.parametrize("wrong", [
    lambda r: scf.condition(r, "%c"),
    lambda r: scf.reduce(r),
    lambda r: scf.reduce_return(r, "%v", int32),
    lambda r: scf.forall_in_parallel(r, lambda inner: None),
])
def test_wrong_terminator_restores_parent(wrong):
    b = scf.RegionBuilder()
    with pytest.raises(ValueError, match="scf"):
        scf.if_(b, "%c", wrong)
    assert not b.lines
    b.begin_if("%c")
    parent = b.lines
    b.begin_if("%c")
    with pytest.raises(ValueError, match="scf"):
        wrong(b)
    assert b.lines is parent and not parent
    b.begin_for("%out", "%i", "%lo", "%hi", "%step", "%arg", "%v", int32)
    with pytest.raises(ValueError, match="scf"):
        wrong(b)
    assert b.lines is parent and not parent
    arith.const(b.bind("%out"), 1, int32)
    b.end()
    verified(b, {"%c": int1})


@pytest.mark.parametrize("emit", [
    lambda b: scf.forall(b, [4], lambda r, i: scf.yield_(r)),
    lambda b: scf.parallel(b, ["%l"], ["%h"], ["%s"], lambda r, i: scf.yield_(r)),
    lambda b: scf.while_(b, [], lambda r: scf.yield_(r), lambda r: None, []),
    lambda b: scf.while_(b, [], lambda r: "%c", lambda r: scf.condition(r, "%c"), []),
])
def test_callback_terminator_ownership(emit):
    b = OpBuilder()
    with pytest.raises(ValueError, match="scf"):
        emit(b)
    assert not b.lines


def test_masked_binding_uses_owning_block():
    def body(child):
        return vector.reduction(NamedResults(child, ["%local"]), "add", "%x", V, float32)

    b = OpBuilder()
    with pytest.raises(ValueError, match="passthru"):
        vector.mask(b, "%m", M, body, [float32], "%seed")
    assert not b.lines
    vector.mask(b, "%m", M, body, [float32])
    verified(b, {"%m": M, "%x": V})


def test_bound_transfer_rejects_second_mask():
    b = OpBuilder()
    with pytest.raises(ValueError, match="already masked"):
        vector.mask(b, "%m", M, lambda c: vector.transfer_read(
            NamedResults(c, ["%local"]), BASE, ["%i"], "%pad", V, "%n"), [V])
    assert not b.lines


def test_bound_parallel_terminator_uses_owning_block():
    def body(child, iv):
        scf.forall_in_parallel(NamedResults(child, []), lambda r: None)
        with pytest.raises(ValueError, match="duplicate"):
            scf.forall_in_parallel(child, lambda r: None)

    b = OpBuilder()
    scf.forall(b, [4], body)
    verified(b, {})
