"""Boundary pairs for related type mutations and isolated builder state."""

import pytest
from mlir import ir

from aic.core.dialects import llvm, llvm_intrinsics, memref, nvgpu, nvvm, vector
from aic.core.dtypes import float32, index, int32, int64
from aic.core.ir.builder import NamedResults, OpBuilder, Value, nested_region, typed_results
from scripts.probe_dialects import verify


def reject(fn, *args, **kwargs):
    b = OpBuilder()
    with pytest.raises((TypeError, ValueError)):
        fn(b, *args, **kwargs)
    assert not b.lines and not b.counts
    assert b.fresh() == "%r1"


def test_callback_rollback_and_scope():
    b = OpBuilder()
    b.reserve(["%r1"])
    assert b.fresh() == "%r2"

    def fail(child, arg):
        assert arg.ty == int32 and arg == "%arg1"
        assert child.create("test.op") == "%r3"
        raise RuntimeError("abort")

    with pytest.raises(RuntimeError, match="abort"):
        nested_region(b, fail, argument_types=[int32])
    assert not b.lines and b.counts == {"r": 3, "arg": 1}
    args, lines, values = nested_region(b, lambda r, arg: r.create("test.op"), argument_types=[int32])
    assert (args, lines, values) == (["%arg2"], ["  %r4 = test.op"], ("%r4",))
    assert b.fresh() == "%r5"

    def outer_emit(child):
        assert b.create("test.outer") == "%r6"
        assert child.create("test.inner") == "%r7"
        raise RuntimeError("abort")

    with pytest.raises(RuntimeError, match="abort"):
        nested_region(b, outer_emit)
    assert b.lines == ["%r6 = test.outer"]
    assert b.fresh() == "%r8"
    for options in (dict(argument_count=-1), dict(argument_count=True), dict(argument_types=int32),
                    dict(argument_types=[int32], argument_count=2)):
        with pytest.raises((TypeError, ValueError)):
            nested_region(b, lambda *_: pytest.fail("unexpected callback"), **options)


def test_result_name_arity():
    lines = []
    for names in (["x"], ["%"], ["%x", "%x"]):
        with pytest.raises(ValueError):
            NamedResults(lines, names)
    binding = NamedResults(lines, ["%x"])
    with pytest.raises(ValueError):
        binding.create("test.op", True)
    assert lines == []
    assert binding.create("test.op") == "%x"
    for names, types in [(("%x", "%y"), [int32]), ("%x", [int32, int32])]:
        with pytest.raises(ValueError):
            typed_results(names, types)
    values = typed_results(("%x", "%y"), [int32, float32])
    assert [(str(v), v.ty) for v in values] == [("%x", int32), ("%y", float32)]


def test_vector_element_rules():
    ty = "vector<4xi16>"
    b = OpBuilder()
    vector.fma(b, "%a", "%b", "%c", ty)
    with ir.Context(), pytest.raises(ir.MLIRError, match="vector.fma"):
        verify(b.lines, {"%a": ty, "%b": ty, "%c": ty})
    for ty in ("vector<4xf32>", "vector<4xi1>", int32):
        reject(llvm_intrinsics.stepvector, ty)
    for ty, mask in (("vector<[4]xf32>", [0, 1]), ("vector<4xf32>", [-2]), ("vector<4xf32>", [8])):
        reject(llvm.shufflevector, "%x", "%y", mask, ty)
    b = OpBuilder()
    llvm_intrinsics.stepvector(b, "vector<4xi8>")
    ty = "vector<[4]xf32>"
    llvm.shufflevector(b, "%x", "%y", [0, 0], ty)
    vector.fma(b, "%x", "%y", "%x", ty)
    with ir.Context():
        verify(b.lines, {"%x": ty, "%y": ty})


def test_reshape_rank_and_layout():
    source = ("%x", "memref<4xf32>")
    for shape, result in [("2xindex", "2x2xi16"), ("2xf32", "2x2xf32"), ("2x1xi32", "2x2xf32"),
                          ("2xi32", "*xf32"), ("?xi32", "2x2xf32"), ("1xi32", "2x2xf32"),
                          ("1xi32", "4xf32, strided<[2]>")]:
        b = OpBuilder()
        memref.reshape(b, source, ("%s", f"memref<{shape}>"), f"memref<{result}>")
        with ir.Context(), pytest.raises(ir.MLIRError, match="memref.reshape"):
            verify(b.lines, {"%x": source[1], "%s": f"memref<{shape}>"})
    b = OpBuilder()
    memref.reshape(b, source, ("%s", "memref<?xi32>"), "memref<*xf32>")
    with ir.Context():
        verify(b.lines, {"%x": source[1], "%s": "memref<?xi32>"})


def test_nvgpu_access():
    src, dst = "memref<4xf32>", "memref<4xf32, 3>"
    args = ("%a", ["%i"], "%b", ["%i"])
    for count, a, b, bypass in [(4, src, src, False), (4, "memref<4xi32>", dst, False),
                                 (1, src, dst, True), (3, src, dst, False),
                                 (4, "memref<4xf32, strided<[2]>>", dst, False)]:
        block = OpBuilder()
        nvgpu.device_async_copy(block, *args, count, a, b, bypass_l1=bypass)
        with ir.Context(), pytest.raises(ir.MLIRError, match="memory space|element type|bypassL1|copy elements|unit stride"):
            verify(block.lines, {"%a": a, "%b": b, "%i": index})
    b = OpBuilder()
    tile = "memref<8x8xf16, 3>"
    nvgpu.ldmatrix(b, "%m", ["%i", "%i"], tile, "vector<1x2xi16>", 1)
    with ir.Context(), pytest.raises(ir.MLIRError, match="same element type"):
        verify(b.lines, {"%m": tile, "%i": index})
    b = OpBuilder()
    nvgpu.device_async_copy(b, *args, 4, src, dst, bypass_l1=True)
    with ir.Context():
        verify(b.lines, {"%a": src, "%b": dst, "%i": index})


def test_nvgpu_arithmetic():
    b = OpBuilder()
    a, rhs, acc = "vector<4x2xf16>", "vector<2x2xi16>", "vector<2x2xf32>"
    nvgpu.mma_sync(b, "%a", "%b", "%c", a, rhs, acc, (16, 8, 16))
    with ir.Context(), pytest.raises(ir.MLIRError, match="same element type"):
        verify(b.lines, {"%a": a, "%b": rhs, "%c": acc})
    for ty, options in [("vector<4xi32>", dict(approx=True, ftz=True)), ("vector<4xf32>", {}),
                        ("vector<4xf32>", dict(approx=True, ftz=True, rounding="rn"))]:
        b = OpBuilder()
        nvgpu.rcp(b, "%x", ty, **options)
        with ir.Context(), pytest.raises(ir.MLIRError, match="nvgpu.rcp"):
            verify(b.lines, {"%x": ty})
    b = OpBuilder()
    nvgpu.rcp(b, "%x", "vector<4xf32>", approx=True, ftz=True)
    with ir.Context():
        verify(b.lines, {"%x": "vector<4xf32>"})


def test_ld_red_signature():
    for op, ty, opts in [("min", float32, {}), ("add", int32, {}), ("max", int32, {"nan": True}),
                         ("min", int32, {"abs": True})]:
        b = OpBuilder()
        data, red = nvvm.tcgen05_ld_red(b, op, "%x", "shape_32x32b", f"vector<16x{ty}>", **opts)
        assert (data.ty, red.ty) == (f"vector<16x{ty}>", int32)
        with ir.Context(), pytest.raises(ir.MLIRError, match="reduction value|reduction kinds|abs or nan"):
            verify(b.lines, {"%x": nvvm.TMEM})
    b = OpBuilder()
    nvvm.tcgen05_ld_red(b, "max", Value("%x", nvvm.TMEM), "shape_32x32b", "vector<16xf32>", float32, abs=True)
    with ir.Context():
        verify(b.lines, {"%x": nvvm.TMEM})


def test_bound_value_roundtrip():
    import pickle
    from aic.core.dialects import arith

    b = OpBuilder()
    a = arith.on(b)
    x = pickle.loads(pickle.dumps(Value("%x", float32)))
    assert x == "%x" and x.ty == float32
    a.addf(x, Value("%y", int32))
    with ir.Context(), pytest.raises(ir.MLIRError, match="%y"):
        verify(b.lines, {"%x": float32, "%y": int32})
    b = OpBuilder()
    a = arith.on(b)
    y = a.addf(x, x)
    assert (str(y), y.ty) == ("%r1", float32)
    assert b.lines == ["%r1 = arith.addf %x, %x : f32"]
    with ir.Context():
        verify(b.lines, {"%x": float32})


def test_signature_helpers():
    from aic.core.ir.builder import check_operands, operand_list, region_operands, unpack_operands

    names = [Value("%a", int32), Value("%b", float32)]
    types = [int32, float32]
    pairs = list(zip(names, types, strict=True))
    assert region_operands("yield", names, types) == pairs
    assert unpack_operands("call", iter(pairs)) == (names, types)
    assert operand_list("call", iter(pairs)) == "%a, %b : i32, f32"
    assert operand_list("call", []) == ""
    assert typed_results(["%a", "%b"], types) == tuple(names)
    for check in (check_operands, region_operands):
        with pytest.raises(ValueError):
            check("call", names, types[:1])
        with pytest.raises(TypeError):
            check("call", [names[0], None], types)
        check("call", names, types[::-1])
    for check in (unpack_operands, operand_list):
        for bad in [[("%a",)], [("%a", "")], [(None, int64)]]:
            with pytest.raises((TypeError, ValueError)):
                check("call", bad)


def test_region_assembly_and_binding():
    from aic.core.dialects import arith, scf
    from aic.core.ir.builder import op_lines

    b = scf.RegionBuilder()
    b.reserve(["%r1"])
    bound = b.bind("%x", "%y")
    body, other = ["  test.a"], ((" else ", ["  test.b"]),)
    assert bound.create("test.if", 2, region=body, other_regions=other) == ("%x", "%y")
    assert b.lines == ["%x, %y = test.if {", "  test.a", "} else {", "  test.b", "}"]
    assert op_lines((), "test.void", trailer=" : i32") == ["test.void : i32"]
    assert b.create("test.multi", 2) == ("%r2", "%r3")
    assert b.create("test.void", 0) == ()
    with pytest.raises(ValueError):
        b.bind("%x")
    with pytest.raises(ValueError):
        b.create("invalid", True)
    b = OpBuilder()
    args, lines, values = nested_region(b, lambda child, x: arith.addf(child, x, x),
                                         argument_names=["%arg"], argument_types=[float32])
    assert args[0].ty == values[0].ty == float32
    assert lines == ["  %r1 = arith.addf %arg, %arg : f32"]
    assert values == ("%r1",)
    args, _, _ = nested_region(b, lambda *_: None, argument_names=[Value("%arg2", int32)], argument_types=[float32])
    assert args[0].ty == float32
