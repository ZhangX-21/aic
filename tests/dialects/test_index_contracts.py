"""Static index, slice and reassociation contracts shared by related builders."""

import pytest
from mlir import ir

from aic.core.dialects import memref, tensor, vector
from aic.core.dtypes import float32, index, int32
from aic.core.ir.builder import OpBuilder, Value
from scripts.probe_dialects import verify


V = "vector<4xf32>"
P = "vector<2xf32>"
A = "vector<2x4xf32>"
S = "vector<[4]xf32>"


def verified(b, inputs):
    with ir.Context():
        verify(b.lines, inputs)


@pytest.mark.parametrize("fn,args", [
    (vector.extract, ("%v", [4], V, float32)),
    (vector.extract, ("%v", [0], A, P)),
    (vector.extract, ("%v", [-2], V, float32)),
    (vector.extract, ("%v", [0], V, int32)),
    (vector.insert, ("%x", "%v", [4], float32, V)),
    (vector.insert, ("%x", "%v", [0], P, A)),
    (vector.insert, ("%x", "%v", [0, 0], float32, V)),
    (vector.transpose, ("%v", [1, 0], A, A)),
    (vector.transpose, ("%v", [0, 0], A, A)),
    (vector.transpose, ("%v", [0], A, A)),
    (vector.transpose, ("%v", [0, 2], A, A)),
    (vector.shuffle, ("%v", "%w", [0, 8], V)),
    (vector.shuffle, ("%v", "%w", [], V)),
    (vector.shuffle, ("%v", "%w", [-2], V)),
    (vector.shuffle, ("%v", "%w", [0], A, "vector<2x3xf32>")),
    (vector.shuffle, ("%v", "%w", [0], V, "vector<4xi32>")),
    (vector.shuffle, ("%v", "%w", [0], S)),
    (vector.interleave, ("%v", "%w", V, V)),
    (vector.interleave, ("%v", "%w", A, "vector<4x4xf32>")),
    (vector.deinterleave, ("%v", V, V)),
    (vector.deinterleave, ("%v", "vector<3xf32>", P)),
    (vector.extract_strided_slice, ("%v", [1], [2], [1], V, V)),
    (vector.extract_strided_slice, ("%v", [3], [2], [1], V, P)),
    (vector.extract_strided_slice, ("%v", [0], [2], [], V, P)),
    (vector.extract_strided_slice, ("%v", [0], [2], [2], V, P)),
    (vector.extract_strided_slice, ("%v", [0], [2], [1], S, "vector<[2]xf32>")),
    (vector.insert_strided_slice, ("%x", "%v", [3], [1], P, V)),
    (vector.insert_strided_slice, ("%x", "%v", [1], [1], P, A)),
    (vector.insert_strided_slice, ("%x", "%v", [0], [1], P, S)),
    (vector.insert_strided_slice, ("%x", "%v", [0], [0], P, V)),
    (vector.scalable_extract, ("%v", 1, S, P)),
    (vector.scalable_insert, ("%x", "%v", 1, P, S)),
])
def test_vector_index_contracts(fn, args):
    b = OpBuilder()
    if ((fn is vector.extract_strided_slice and not args[3])
            or (fn is vector.insert_strided_slice and len(args[2]) == 1 and args[-1] == A)):
        with pytest.raises(ValueError, match="stride"):
            fn(b, *args)
        assert not b.lines
        return
    fn(b, *args)
    if fn is vector.shuffle:
        inputs = {"%v": args[3], "%w": args[-1]}
    elif fn in (vector.insert, vector.insert_strided_slice, vector.scalable_insert):
        inputs = {"%x": args[-2], "%v": args[-1]}
    elif fn is vector.interleave:
        inputs = {"%v": args[-2], "%w": args[-2]}
    else:
        inputs = {"%v": args[-2]}
    if fn is vector.insert and args[-2:] == (P, A):
        # The verifier accepts a shorter subvector. Keep both explicit types intact.
        assert b.lines == [f"%r1 = vector.insert %x, %v [0] : {P} into {A}"]
        verified(b, inputs)
    else:
        with pytest.raises(ir.MLIRError, match="vector[.]"):
            verified(b, inputs)


def test_position_and_shuffle_boundaries():
    b = OpBuilder()
    x = Value("%x", A)
    row = vector.extract(b, x, iter([1]), A, V)
    vector.insert(b, row, x, [Value("%i", index)], V, A)
    lane = vector.extract(b, row, [-1], V, float32)
    vector.insert(b, lane, row, [3], float32, V)
    assert vector.shuffle(b, row, "%p", [0, -1, 5], V, P).ty == "vector<3xf32>"
    vector.transpose(b, x, iter([1, 0]), A, "vector<4x2xf32>")
    verified(b, {"%x": A, "%i": index, "%p": P})


def test_slices_and_scalable_positions():
    b = OpBuilder()
    piece = vector.extract_strided_slice(b, "%v", [1], [2], [1], V, P)
    vector.insert_strided_slice(b, piece, "%a", [1, 2], [1], P, A)
    vector.extract_strided_slice(b, "%a", [0], [1], [1], A, "vector<1x4xf32>")
    part = vector.scalable_extract(b, "%s", 2, S, P)
    vector.scalable_insert(b, part, "%s", 2, P, S)
    verified(b, {"%a": A, "%v": V, "%s": S})


@pytest.mark.parametrize("src,dst", [
    (V, "vector<8xf32>"), (A, "vector<2x8xf32>"), (S, "vector<[8]xf32>"),
])
def test_interleave_preserves_outer_dimensions(src, dst):
    b = OpBuilder()
    packed = vector.interleave(b, "%x", "%y", src, dst)
    assert [r.ty for r in vector.deinterleave(b, packed, dst, src)] == [src, src]
    verified(b, {"%x": src, "%y": src})


def reshape(b, kind, expand, small, large, groups, sizes):
    src, dst = (small, large) if expand else (large, small)
    source = (Value("%x", src), src)
    if kind == "tensor":
        return tensor.reshape(b, source, groups, dst, output_shape=sizes if expand else None)
    if expand:
        return memref.expand_shape(b, source, groups, sizes, dst)
    return memref.collapse_shape(b, source, groups, dst)


@pytest.mark.parametrize("kind", ["memref", "tensor"])
@pytest.mark.parametrize("expand", [False, True])
@pytest.mark.parametrize("small,groups", [
    ("7xf32", [[0, 1]]), ("?xf32", [[0, 1]]), ("8xi32", [[0, 1]]),
    ("8xf32", [[0]]), ("8xf32", [[0, 0]]), ("8xf32", [[1, 0]]),
    ("8xf32", [[]]), ("8xf32", [[0], [1]]), (float32, []),
    ("4x2xf32", [[0], [1]]),
])
def test_bad_reassociation(kind, expand, small, groups):
    b = OpBuilder()
    src, dst = f"{kind}<{small}>", f"{kind}<2x4xf32>"
    reshape(b, kind, expand, src, dst, groups, [2, 4])
    assert str(groups) in b.lines[0]
    with pytest.raises(ir.MLIRError, match=kind + r'[.](collapse|expand)_shape'):
        verified(b, {"%x": src if expand else dst})


@pytest.mark.parametrize("kind", ["memref", "tensor"])
@pytest.mark.parametrize("expand", [False, True])
@pytest.mark.parametrize("small,large,groups,sizes", [
    ("8xf32", "2x4xf32", [[0, 1]], [2, 4]),
    ("2x12xf32", "2x3x4xf32", [[0], [1, 2]], [2, 3, 4]),
    ("?xf32", "?x4xf32", [[0, 1]], ["%n", 4]),
    (float32, "1x1xf32", [], [1, 1]),
])
def test_reassociation(kind, expand, small, large, groups, sizes):
    b = OpBuilder()
    small, large = f"{kind}<{small}>", f"{kind}<{large}>"
    result = reshape(b, kind, expand, small, large, map(iter, groups), sizes)
    assert result.ty == (large if expand else small)
    verified(b, {"%x": small if expand else large, "%n": index})


@pytest.mark.parametrize("offsets,sizes,dst", [
    ([1], [2], "tensor<4xf32>"), ([3], [2], "tensor<2xf32>"),
    ([-1], [2], "tensor<2xf32>"), ([0], [2], "tensor<2xi32>"),
    ([0], [2], "tensor<f32>"), ([0], ["%n"], "tensor<2xf32>"),
])
def test_invalid_tensor_slice(offsets, sizes, dst):
    b = OpBuilder()
    tensor.extract_slice(b, ("%x", "tensor<4xf32>"), offsets, sizes, dst)
    with pytest.raises(ir.MLIRError, match="expected (element type|offsets|type)|slice along dimension"):
        verified(b, {"%x": "tensor<4xf32>", "%n": index})


def test_tensor_slice_rank_reduction_and_dynamic_size():
    b = OpBuilder()
    x = ("%x", "tensor<2x4xf32>")
    tensor.extract_slice(b, x, [1, 1], [1, 2], "tensor<2xf32>")
    tensor.extract_slice(b, x, [0, "%i"], [1, "%n"], "tensor<?xf32>")
    verified(b, {"%x": x[1], "%i": index, "%n": index})
