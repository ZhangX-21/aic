"""Independent contract tests for shared syntax and type inspection."""

import pytest
from mlir import ir

from aic.core.dtypes import FLOAT_WIDTHS, float32, index, int1, int32
from aic.core.ir import asm
from aic.core.ir.builder import Value


def test_assembly_fragments():
    text = 'φ"\\\n'
    with ir.Context():
        assert ir.StringAttr(ir.Attribute.parse(asm.string(text))).value == text
        assert float(ir.FloatAttr(ir.Attribute.parse(asm.float_attr(1.25, float32))).value) == 1.25
    assert asm.functional_type([], []) == "() -> ()"
    assert asm.functional_type([int32], [int1, index]) == "(i32) -> (i1, index)"
    sig = ": " + asm.functional_type([float32, float32], [float32])
    assert asm.generic_op("arith.addf", ["%x", "%y"], sig) == '"arith.addf"(%x, %y) : (f32, f32) -> f32'
    assert asm.index_list([0, "%n", 2]) == "[0, %n, 2]"
    assert asm.block_header(["%x", "%y"], [float32, index]) == "^bb0(%x: f32, %y: index):"
    with pytest.raises(ValueError):
        asm.block_header(["%x"], [])


def test_float_widths_match_mlir():
    with ir.Context():
        for ty, width in FLOAT_WIDTHS.items():
            assert ir.FloatType(ir.Type.parse(ty)).width == width


def test_shape_types():
    ty = "memref<4x?xvector<8xf16>, strided<[?, 1]>, 3>"
    assert asm.split_top_level(ty + ", (i32, i32) -> i1") == [ty, "(i32, i32) -> i1"]
    assert asm.shape_and_element(ty) == (["4", "?"], "vector<8xf16>")
    assert asm.rank(ty) == 2 and asm.rank("tensor<f32>") == 0
    assert asm.numeric_element(ty, memref=True) == asm.element_type(ty) == "vector<8xf16>"
    assert asm.numeric_element(ty) == ty
    assert asm.mask_type("vector<[8]xf32>") == "vector<[8]xi1>"
    assert asm.mask_type("tensor<4x?xi32>") == "tensor<4x?xi1>"
    assert asm.mask_type(int32) == int1
    assert asm.float_width("vector<4xf16>") == 16
    assert asm.mask_type("vector < [ 4 ] x f32>") == "vector < [ 4 ] x i1>"
    assert asm.scalable_axes("vector <2x[ 4 ]xf32>") == (1,)
    assert asm.scalable_axes("vector<4xf32>") == ()
    with pytest.raises(TypeError):
        asm.float_width(int32)


def test_memory_metadata():
    ty = "memref<?x4xf32, strided<[?, 1], offset: 2>, 3>"
    spaced = ty.replace("memref<", "memref <")
    assert asm.memref_metadata("load", ty) == (["?", "4"], float32, "3", (2, [None, 1]))
    assert asm.memref_metadata("load", spaced) == asm.memref_metadata("load", ty)
    asm.check_allocation("alloc", spaced, ["%n"], ["%stride"])
    with pytest.raises(ValueError, match="layout symbols"):
        asm.check_allocation("alloc", spaced, ["%n"])
    assert asm.memref_metadata("load", "memref<2x?xf32>")[-1] == (0, [None, 1])
    assert asm.memref_metadata("load", "memref<2xf32, #layout>")[-1] is None
    with pytest.raises(ValueError):
        asm.memref_metadata("load", "memref<2xf32, strided<[1, 1]>>")
    assert asm._layout_symbols("affine_map<(d0)[s0,s1] -> (d0 + s0 + s1)>") == 2
    assert asm._layout_symbols("#unknown") is None
    i = Value("%i", index)
    asm.check_allocation("alloc", ty, [i], [i])
    asm.check_access("memref.load", ("%m", ty), [i, i])
    with pytest.raises(ValueError):
        asm.check_allocation("alloc", ty, [i, i], [])
    with pytest.raises(ValueError):
        asm.check_allocation("alloc", ty, [i], [])
    with pytest.raises(ValueError):
        asm.check_access("memref.load", ("%m", ty), [i])
    for alignment in (None, 1, 16):
        asm.check_alignment("load", alignment)
    for alignment in (True, 0, 3, 2**63):
        with pytest.raises(ValueError):
            asm.check_alignment("load", alignment)


def test_shape_relations():
    expanded = "tensor<2x4x?xf32>"
    asm.check_output_shape("expand", expanded, [2, 4, Value("%i", index)])
    assert asm.matrix_shape([16, 8, 4], 3) == (16, 8, 4)
    with pytest.raises(ValueError):
        asm.check_output_shape("expand", expanded, [2, 4])
    for dims in ([16, 8], [16, 8, 0], [16, 8, True]):
        with pytest.raises(ValueError):
            asm.matrix_shape(dims, 3)


def test_integer_width():
    from aic.core.dtypes import check_integer_type

    for ty in (index, int1, "i37"):
        check_integer_type(ty)
    for ty in ("i0", "si32", "i-1", "tensor<i32>", float32):
        with pytest.raises(TypeError):
            check_integer_type(ty)
