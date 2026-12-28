"""Builder contracts for the interface audit, including cases outside single-op MLIR fixtures."""

import pytest
from mlir import ir

from aic.core.dialects import arith, gpu, llvm, llvm_intrinsics, memref, nvgpu, nvvm, scf, vector
from aic.core.dtypes import float16, float32, int1, int32, int64
from aic.core.ir.builder import OpBuilder, Value
from scripts.probe_dialects import verify


def test_preassigned_result_is_reserved():
    b = scf.RegionBuilder()
    arith.const(b.bind("%r1"), 1, int32)
    assert arith.const(b, 2, int32) == "%r2"
    with ir.Context():
        assert ir.Module.parse("func.func @test() {\n" + "\n".join(b.lines) + "\nreturn\n}").operation.verify()


@pytest.mark.parametrize("emit", [llvm.mlir_global_ctors, llvm.mlir_global_dtors])
def test_global_initializers_distinguish_omitted_and_empty_data(emit):
    b = OpBuilder()
    emit(b, ["f"], [1])
    before = b.lines.copy()
    for priorities, data in [([1], []), ([], None), ([1, 2], None)]:
        with pytest.raises(ValueError):
            emit(b, ["f"], priorities, data=data)
        assert b.lines == before


def test_switch_labels_reach_mlir():
    b = OpBuilder()
    scf.index_switch(b, "%i", [1, 1], [lambda _: None] * 2, lambda _: None)
    assert "\n".join(b.lines).count("case 1") == 2


@pytest.mark.parametrize("emit", [
    lambda b, x: gpu.launch(b, ["%i", x, "%k"], ["%j"] * 3, lambda *_: None),
    lambda b, x: llvm.call(b, x, [], []),
    lambda b, x: llvm.load(b, x, int32),
    lambda b, x: llvm.store(b, x, "%ptr", int32),
    lambda b, x: gpu.all_reduce(b, x, int32, op="add"),
    lambda b, x: gpu.wait(b, [x]),
    lambda b, x: scf.parallel(b, ["%i"], ["%j"], [x], lambda *_: None),
    lambda b, x: memref.view(b, ("%m", "memref<8xi8>"), x, [], "memref<2xf32>"),
    lambda b, x: vector.load(b, ("%m", "memref<8xf32>"), [x], "vector<2xf32>"),
    lambda b, x: nvgpu.device_async_wait(b, x),
    lambda b, x: nvgpu.tma_async_store(b, "%m", "%d", [x], "memref<8xf32>", "!descriptor"),
    lambda b, x: llvm_intrinsics.dbg_declare(b, x, "#var"),
    lambda b, x: llvm_intrinsics.dbg_value(b, x, int32, "#var"),
    lambda b, x: nvvm.mbarrier_arrive(b, "%p", count=x),
    lambda b, x: nvvm.tcgen05_mma(b, "%d", "%a", "%b", "%id", x, float16, "cta_1"),
])
def test_explicit_operand_preserved(emit):
    b, raw = OpBuilder(), OpBuilder()
    emit(b, Value("%x", float32))
    emit(raw, "%x")
    assert b.lines == raw.lines
    assert "%x" in "\n".join(b.lines)


@pytest.mark.parametrize("emit,types,reason", [
    (lambda b: nvvm.prefetch_valid_addr(b, "L2", "%p"), {"%p": nvvm.PTR}, "cacheLevel"),
    (lambda b: nvvm.tensormap_replace(b, "global_address", "%p", new_value="%v", new_value_type=int32),
     {"%p": nvvm.GLOBAL, "%v": int32}, "global_address"),
    (lambda b: nvvm.redux_sync(b, "add", "%x", "%mask", float32), {"%x": float32, "%mask": int32}, "reduction kind"),
    (lambda b: nvvm.tcgen05_ld(b, "%p", "shape_16x64b", int32), {"%p": nvvm.TMEM}, "expected builtin.vector"),
])
def test_nvvm_diagnostics(emit, types, reason):
    b = OpBuilder()
    emit(b)
    with ir.Context(), pytest.raises(ir.MLIRError, match=reason):
        verify(b.lines, types)


@pytest.mark.parametrize("options", [
    {}, dict(new_value="%x"), dict(new_value_attr=1, new_value_type=int32),
    dict(new_value="%x", new_value_type=int32, new_value_attr=1),
])
def test_tensormap_requires_one_complete_value(options):
    b = OpBuilder()
    with pytest.raises(ValueError, match="tensormap.replace"):
        nvvm.tensormap_replace(b, "rank", "%p", **options)
    assert not b.lines


@pytest.mark.parametrize("emit", [
    lambda b, x: llvm_intrinsics.experimental_constrained_fadd(b, "%a", "%b", int32),
    lambda b, x: llvm_intrinsics.experimental_constrained_ldexp(b, "%a", x, exponent_type=float32),
])
def test_reject_before_emitting(emit):
    b = OpBuilder()
    with pytest.raises((TypeError, ValueError)):
        emit(b, Value("%x", float32))
    assert b.lines == []


@pytest.mark.parametrize("name", [
    "fpext", "fptrunc", "sitofp", "uitofp", "fptosi", "fptoui", "lrint", "llrint", "lround", "llround",
])
def test_invalid_constrained_conversion(name):
    emit = getattr(llvm_intrinsics, "experimental_constrained_" + name)
    b = OpBuilder()
    ty = "vector<4xi32>"
    with pytest.raises((TypeError, ValueError)):
        emit(b, Value("%x", ty), ty, ty)
    assert b.lines == []


def test_result_types_and_order():
    b = OpBuilder()
    mem, token = gpu.alloc(b, "memref<4xf32>", async_=True)
    assert (mem.ty, token.ty) == ("memref<4xf32>", gpu.ASYNC_TOKEN)
    assert gpu.dealloc(b, (mem, mem.ty), async_dependencies=(token,)) == ()
    assert gpu.wait(b, [token], async_=True).ty == gpu.ASYNC_TOKEN
    data, valid = gpu.shuffle(b, "idx", "%v", "%off", "%width")
    assert (data.ty, valid.ty) == (float32, int1)
    assert nvvm.redux_sync(b, "fmax", data, "%mask", float32).ty == float32
    assert nvvm.mbarrier_arrive(b, "%p", result_type=None) == ()
    assert nvvm.mbarrier_arrive(b, "%p").ty == int64
    assert llvm.extractvalue(b, "%s", [1, 2], "!llvm.struct<(i32, !llvm.array<3 x f32>)>").ty == float32
    assert llvm_intrinsics.experimental_constrained_fcmp(b, "olt", data, data).ty == int1
