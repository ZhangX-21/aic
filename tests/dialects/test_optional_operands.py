"""Exercise optional SSA parameters independently of the default signature probes."""

import inspect

import pytest
from mlir import ir

from aic.core.dialects import arith, gpu, llvm_intrinsics, memref, nvgpu, nvvm, scf, tensor, vector
from aic.core.dtypes import float16, float32, index, int1, int32
from aic.core.ir.builder import OpBuilder, Value, nested_region
from scripts.probe_dialects import fixture, verify


def test_bind_rejects_visible_results_and_block_arguments():
    b = scf.RegionBuilder()
    arith.const(b, 1, int32)
    bound = b.bind("%chosen")
    arith.const(bound, 2, int32)
    with pytest.raises(ValueError, match="one operation"):
        arith.const(bound, 3, int32)
    before = b.lines.copy()
    for name in ("%r1", "%chosen"):
        with pytest.raises(ValueError, match="duplicate SSA"):
            b.bind(name)
        with pytest.raises(ValueError, match="duplicate SSA"):
            nested_region(b, lambda *_: None, argument_types=[int32], argument_names=[name])
    assert b.lines == before


def test_branch_names_have_lexical_scope():
    b = scf.RegionBuilder()
    b.begin_if("%cond", ["%out"], [int32])
    for branch in range(2):
        if branch:
            b.otherwise()
        with pytest.raises(ValueError, match="duplicate SSA"):
            b.bind("%out")
        val = arith.const(b.bind("%local"), branch, int32)
        scf.yield_(b, [(val, int32)])
    b.end()
    with pytest.raises(ValueError, match="duplicate SSA"):
        b.bind("%out")
    arith.const(b.bind("%local"), 2, int32)
    with ir.Context():
        verify(b.lines, {"%cond": int1})


def test_loop_scope_restores_outer_names():
    b = scf.RegionBuilder()
    b.begin_for("%out", "%iv", "%lo", "%hi", "%step", "%iter", "%x", int32)
    for name in ("%out", "%iv", "%iter"):
        with pytest.raises(ValueError, match="duplicate SSA"):
            b.bind(name)
    scf.yield_(b, [("%iter", int32)])
    b.end()
    arith.const(b.bind("%iter"), 1, int32)
    with ir.Context():
        verify(b.lines, {"%lo": index, "%hi": index, "%step": index, "%x": int32})


def test_launch_dependencies_are_never_silently_dropped():
    dims = ["%n"] * 3
    deps = [Value("%t0", gpu.ASYNC_TOKEN), Value("%t1", gpu.ASYNC_TOKEN)]
    b = OpBuilder()
    with pytest.raises(ValueError, match="async_"):
        gpu.launch(b, dims, dims, lambda *_: pytest.fail("entered body"), async_dependencies=deps)
    assert not b.lines
    token = gpu.launch(b, dims, dims, lambda *_: None, async_=True, async_dependencies=iter(deps))
    assert token.ty == gpu.ASYNC_TOKEN
    assert "async [%t0, %t1]" in b.lines[0]
    with ir.Context():
        verify(b.lines, {"%n": index, "%t0": gpu.ASYNC_TOKEN, "%t1": gpu.ASYNC_TOKEN})


@pytest.mark.parametrize("write", [False, True])
@pytest.mark.parametrize("order,shape", [(None, "2x4"), ("d1, d0", "4x2"), ("d1, 0", "2")])
def test_transfer_mask_axes(write, order, shape):
    if write and order == "d1, 0":
        # Project away a memory dimension. Writes cannot broadcast.
        order, ty = "d1", "vector<2xf32>"
    else:
        ty = "vector<2x4xf32>"
    perm = f"affine_map<(d0, d1) -> ({order})>" if order else None
    base = ("%buf", "memref<8x8xf32>")
    indices = ["%i", "%j"]
    b = OpBuilder()

    def emit(mask):
        if write:
            vector.transfer_write(b, "%x", base, indices, ty, mask=mask, permutation_map=perm)
        else:
            vector.transfer_read(b, base, indices, "%x", ty, mask=mask, permutation_map=perm)

    for bad in ("vector<8xi1>", f"vector<{shape}xi32>", int1):
        b = OpBuilder()
        emit(Value("%mask", bad))
        with ir.Context(), pytest.raises(ir.MLIRError, match="%mask"):
            verify(b.lines, {"%buf": base[1], "%i": index, "%j": index, "%x": ty if write else float32, "%mask": bad})
    b = OpBuilder()
    mask = Value("%mask", f"vector<{shape}xi1>")
    emit(mask)
    with ir.Context():
        verify(b.lines, {"%buf": base[1], "%i": index, "%j": index, "%x": ty if write else float32, "%mask": mask.ty})


# Test every occurrence across opcode families, including delegated helpers.
OPTIONAL = {
    gpu: "async_dependencies dynamic_shared_memory_size lane".split(),
    nvvm: ("predicate barrier_id number_of_threads membermask multicast_mask count ticks cp_size l2_cache_hint "
           "byte_mask im2col_offsets lower_stride upper_stride tensor_size scale_input_d disable_output_lane "
           "zero_col_mask offset random_bits scale_factor hi").split(),
    nvgpu: "predicate multicast_mask random_bits src_elements".split(),
    llvm_intrinsics: ["pass_thru"],
    vector: ["mask", "passthru", "acc"],
    memref: ["dynamic_result_size"],
}


def optional_cases():
    for module, names in OPTIONAL.items():
        for name, fn in inspect.getmembers(module, inspect.isfunction):
            if name.startswith("_") or fn.__module__ != module.__name__:
                continue
            key = module.__name__.split(".")[-1] + "." + name
            for param in inspect.signature(fn).parameters.values():
                if param.name in names and param.default is not inspect.Parameter.empty:
                    yield pytest.param(fn, key, param.name, id=key + "." + param.name)


@pytest.mark.parametrize("fn,key,param", list(optional_cases()))
def test_optional_operand_preserved(fn, key, param):
    args, kwargs = fixture(key, fn)
    b = OpBuilder()
    call = inspect.signature(fn).bind(b, *args, **kwargs)
    bad = Value("%bad", "i37")
    if param == "async_dependencies":
        call.arguments["async_"] = True
    if param == "lane":
        call.arguments["broadcast_type"] = "specific_lane"
    if param in ("async_dependencies", "tensor_size", "lower_stride", "im2col_offsets"):
        bad = [bad]
    if key == "nvgpu.truncf":
        call.arguments.update(src=float32, dst=float16, rnd="rs")
    if key == "memref.realloc":
        call.arguments["result_type"] = "memref<?xf32>"
    if key == "vector.mask":
        call.arguments.update(body=lambda r: vector.transfer_read(
            r, ("%buf", "memref<4xf32>"), ["%i"], "%pad", "vector<4xf32>"), result_types=["vector<4xf32>"])
    call.arguments[param] = bad
    fn(*call.args, **call.kwargs)
    assert "%bad" in "\n".join(b.lines)
    raw = OpBuilder()
    call.arguments.update(builder=raw)
    call.arguments[param] = ["%bad"] if isinstance(bad, list) else "%bad"
    fn(*call.args, **call.kwargs)
    assert b.lines == raw.lines


@pytest.mark.parametrize("emit", [
    lambda b, x: gpu.warp_execute_on_lane_0(b, "%i", 32, lambda *_: None, args=[(x, float32)]),
    lambda b, x: gpu.launch_func(b, "@g::@k", ["%i"] * 3, ["%j"] * 3, async_object=(x, "!llvm.ptr")),
    lambda b, x: gpu.barrier(b, named_barrier=(x, "!gpu.named_barrier")),
    lambda b, x: nvvm.inline_ptx(b, "nop;", read_write=[(x, int32)]),
    lambda b, x: llvm_intrinsics.assume(b, "%cond", [("align", [(x, "!llvm.ptr")])]),
    lambda b, x: scf.forall(b, [x], lambda *_: None),
    lambda b, x: scf.forall(b, [4], lambda *_: None, shared_outs=[(x, "tensor<4xf32>")]),
    lambda b, x: tensor.reshape(b, ("%a", "tensor<?xf32>"), [[0, 1]], "tensor<?x2xf32>", output_shape=[x, 2]),
    lambda b, x: tensor.extract_slice(b, ("%a", "tensor<?xf32>"), [x], [2], "tensor<2xf32>"),
    lambda b, x: vector.extract(b, "%a", [x], "vector<4xf32>", float32),
    lambda b, x: vector.insert(b, "%a", "%b", [x], float32, "vector<4xf32>"),
])
def test_nested_optional_operands(emit):
    b = OpBuilder()
    emit(b, Value("%bad", "i37"))
    raw = OpBuilder()
    emit(raw, "%bad")
    assert "%bad" in "\n".join(b.lines)
    assert b.lines == raw.lines
