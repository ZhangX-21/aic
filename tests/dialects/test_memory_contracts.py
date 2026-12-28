"""Relations that cannot be tested by changing only the SSA type."""

import inspect

import pytest
from mlir import ir

from aic.core.dialects import bufferization, llvm_intrinsics as intr, llvm, memref, nvgpu, nvvm, vector
from aic.core.dtypes import float32, index, int32, int64
from aic.core.ir.builder import OpBuilder, Value
from scripts.probe_dialects import exercise, fixture, translate, verify


M = "memref<4xf32>"
B = (Value("%b", M), M)
V = "vector<4xf32>"
I = "vector<4xi32>"
MASK = "vector<4xi1>"
INDEX = "vector<4xindex>"


def reject(fn, *args, **kwargs):
    b = OpBuilder()
    with pytest.raises((TypeError, ValueError)):
        fn(b, *args, **kwargs)
    assert not b.lines and not b.counts


def verified(b, types):
    with ir.Context():
        verify(b.lines, types)


@pytest.mark.parametrize("fn", [vector.load, vector.store])
def test_memory_element_and_stride(fn):
    def emit(b, ty, base=B, alignment=4):
        extra = [Value("%x", ty)] if fn == vector.store else []
        return fn(b, *extra, base, ["%i"], ty, alignment=alignment)

    for ty, base in [(I, M), (V, "memref<8xf32, strided<[2]>>"),
                     (V, "memref<8xf32, strided<[-1]>>"), ("vector<2x4xf32>", M)]:
        b = OpBuilder()
        emit(b, ty, ("%b", base))
        with pytest.raises(ir.MLIRError, match="vector[.]" + fn.__name__):
            verified(b, {"%b": base, "%i": index, "%x": ty})
    reject(emit, V, alignment=3)
    b = OpBuilder()
    emit(b, V)
    verified(b, {"%b": M, "%x": V, "%i": index})


@pytest.mark.parametrize("fn", [
    vector.maskedload, vector.maskedstore, vector.expandload, vector.compressstore, vector.gather, vector.scatter,
])
def test_masked_access(fn):
    read = fn in (vector.maskedload, vector.expandload, vector.gather)
    indexed = fn in (vector.gather, vector.scatter)

    def emit(b, mask=MASK, data=V, index=INDEX):
        def pair(name, ty):
            return Value(name, ty), ty
        indices = [pair("%idx", index)] if indexed else []
        results = [V] if read else []
        return fn(b, B, ["%i"], *indices, pair("%mask", mask), pair("%data", data), *results)

    def check_access(mask=MASK, data=V, idx=INDEX):
        b = OpBuilder()
        emit(b, mask, data, idx)
        inputs = {"%b": M, "%i": index, "%mask": mask, "%data": data, "%idx": idx}
        if mask == "vector<[4]xi1>" and fn not in (vector.expandload, vector.compressstore):
            # MLIR checks the lane count here but permits different scalability.
            assert f"{mask}, {data}" in b.lines[0]
            verified(b, inputs)
        else:
            with pytest.raises(ir.MLIRError, match="vector[.]" + fn.__name__):
                verified(b, inputs)

    for ty in ("vector<2xi1>", "vector<[4]xi1>", I):
        check_access(mask=ty)
    check_access(data=I)
    check_access(data="vector<2xf32>")
    if indexed:
        check_access(idx="vector<3xindex>")
        check_access(idx=V)
    b = OpBuilder()
    emit(b)
    verified(b, {"%b": M, "%i": index, "%mask": MASK, "%data": V, "%idx": INDEX})


@pytest.mark.parametrize("fn,args", [
    (memref.copy, (B, ("%d", "memref<3xf32>"))),
    (memref.copy, (B, ("%d", "memref<4xi32>"))),
    (memref.cast, (B, "memref<3xf32>")),
    (memref.cast, (B, "memref<4xf32, 3>")),
    (memref.cast, (B, "memref<4xf32, strided<[2]>>")),
    (memref.memory_space_cast, (B, "memref<?xf32, 3>")),
    (memref.view, (("%m", "memref<16xi8>"), "%i", [], "memref<?xf32>")),
    (memref.view, (("%m", "memref<16xi8>"), "%i", ["%i"], M)),
    (memref.view, (B, "%i", [], M)),
    (memref.view, (("%m", "memref<16xi8>"), "%i", [], "memref<4xf32, 3>")),
    (memref.subview, (B, [0], [2], [1], "memref<3xf32>")),
    (memref.subview, (B, [0], [2], [2], "memref<2xf32>")),
    (memref.subview, (B, [3], [2], [1], "memref<2xf32>")),
    (memref.subview, (B, [0], [2], [], "memref<2xf32>")),
    (memref.reinterpret_cast, (B, 0, [4], [2], M)),
    (memref.reinterpret_cast, (B, 1, [4], [1], M)),
    (memref.realloc, (B, "memref<2x2xf32>")),
    (memref.transpose, (B, [1], M)),
    (bufferization.to_tensor, (B, "tensor<2xf32>")),
    (bufferization.materialize_in_destination, (("%v", "tensor<4xi32>"), B)),
])
def test_incompatible_buffers(fn, args):
    if (fn is memref.view and args[0][0] == "%m" and len(args[2]) != args[3].count("?")
            or fn is memref.subview and not args[3]):
        reject(fn, *args)
        return
    b = OpBuilder()
    fn(b, *args)
    inputs = dict(arg for arg in args if isinstance(arg, tuple))
    reason = "memref[.]|bufferization[.]|different memory spaces|expected result type|shapes do not match"
    if fn is memref.transpose:
        reason = "undeclared identifier"
    with pytest.raises(ir.MLIRError, match=reason):
        verified(b, {**inputs, "%i": index})


def test_compatible_views():
    b = OpBuilder()
    memref.copy(b, B, ("%d", "memref<4xf32, 3>"))
    memref.cast(b, B, "memref<?xf32>")
    memref.cast(b, B, "memref<*xf32>")
    memref.view(b, ("%m", "memref<16xi8>"), "%i", iter(["%n"]), "memref<?xf32>")
    memref.subview(b, B, [1], [2], [2], "memref<2xf32, strided<[2], offset: 1>>")
    memref.reinterpret_cast(b, B, 0, [4], [1], M)
    verified(b, {"%b": M, "%d": "memref<4xf32, 3>", "%m": "memref<16xi8>", "%i": index, "%n": index})


def test_transfer_without_explicit_mask():
    reject(vector.transfer_read, B, ["%i"], "%pad", V, in_bounds=[False, False])
    for emit in (
        lambda b: vector.transfer_write(b, "%v", B, ["%i"], V, permutation_map="affine_map<(d0) -> (0)>"),
        lambda b: vector.transfer_read(b, B, ["%i"], "%pad", "vector<3xi8>"),
        lambda b: vector.transfer_read(b, B, ["%i"], "%pad", V, permutation_map="affine_map<(d0) -> (d0, d0)>"),
    ):
        b = OpBuilder()
        emit(b)
        with pytest.raises(ir.MLIRError, match="vector.transfer_"):
            verified(b, {"%b": M, "%i": index, "%v": V, "%pad": float32})


@pytest.mark.parametrize("fn,args", [
    (intr.get_active_lane_mask, ("%base", "%n", I)),
    (intr.get_active_lane_mask, ("%base", "%n", MASK, int32, int64)),
    (intr.vector_repeat, ("%x", I, I)),
    (intr.vector_repeat, ("%x", I, "vector<[2]xi32>")),
    (intr.vector_deinterleave2, ("%x", I, I)),
    (intr.vector_interleave2, ("%x", "%y", I, I)),
    (intr.vector_insert, ("%x", "%y", 1, "vector<2xf32>", V)),
    (intr.vector_extract, ("%x", 4, V, "vector<2xf32>")),
    (intr.matrix_transpose, ("%x", 2, 3, V, V)),
    (intr.matrix_multiply, ("%x", "%y", 2, 2, 2, V, I, V)),
    (intr.masked_load, ("%p", "%k", V, "vector<2xi1>")),
    (intr.masked_gather, ("%p", "%k", V, "vector<2x!llvm.ptr>", MASK)),
    (intr.vp_merge, ("%k", "%x", "%y", "%n", "vector<2xi1>", V)),
    (intr.vp_reduce_fadd, ("%a", "%x", "%k", "%n", I, MASK)),
])
def test_intrinsic_relations(fn, args):
    reject(fn, *args)


@pytest.mark.parametrize("fn,args,types,reason", [
    (nvvm.sparse_compress, ("%desc", "%x", 2, "vector<8xi8>", int32, "vector<3xi8>"),
     {"%desc": int32, "%x": "vector<8xi8>"}, "half as many"),
    (nvvm.sparse_decompress, ("%meta", "%x", 2, 4, int32, "vector<3xi8>", "vector<8xi8>"),
     {"%meta": int32, "%x": "vector<3xi8>"}, "sparsity factor"),
    (nvgpu.extf, ("%x", "vector<3xf16>", V), {"%x": "vector<3xf16>"}, "shapes must match"),
    (nvgpu.truncf, ("%x", V, "vector<2xf16>"), {"%x": V}, "shapes must match"),
    (nvgpu.mma_sync, ("%a", "%b", "%c", "vector<3x2xf16>", "vector<2x2xf16>", "vector<2x2xf32>", (16, 8, 16)),
     {"%a": "vector<3x2xf16>", "%b": "vector<2x2xf16>", "%c": "vector<2x2xf32>"}, "warp-wide matrix A"),
])
def test_gpu_shape_diagnostics(fn, args, types, reason):
    b = OpBuilder()
    fn(b, *args)
    with ir.Context(), pytest.raises(ir.MLIRError, match=reason):
        verify(b.lines, types)


@pytest.mark.parametrize("register,ty,ranged", nvvm._SREGS)
def test_special_registers(register, ty, ranged):
    fn = getattr(nvvm, "read_ptx_sreg_" + register.replace(".", "_"))
    b = OpBuilder()
    fn(b, int32 if ty == int64 else int64)
    with ir.Context(), pytest.raises(ir.MLIRError, match="result #0 must be"):
        verify(b.lines, {})
    b = OpBuilder()
    assert fn(b).ty == ty
    if ranged:
        for bounds in ((1,), (1, 2, 3)):
            reject(fn, range=bounds)
        invalid = OpBuilder()
        fn(invalid, range=(2, 2))
        with ir.Context(), pytest.raises(ir.MLIRError, match="invalid range attribute"):
            verify(invalid.lines, {})
        # Range values, like integer literals, are chosen by the caller.
        wide = OpBuilder()
        fn(wide, range=(0, 1 << 32))
        assert "4294967296" in wide.lines[0]
        for bounds in ((0, 0), (-1, -1), (0, 32)):
            fn(b, range=bounds)
    verified(b, {})


def memory_builders(*modules):
    for module in modules:
        for name, fn in inspect.getmembers(module, inspect.isfunction):
            if not name.startswith("_") and fn.__module__ == module.__name__:
                yield f"{module.__name__.split('.')[-1]}.{name}", fn, inspect.signature(fn)


@pytest.mark.parametrize("key,fn,sig", [
    pytest.param(key, fn, sig, id=key)
    for key, fn, sig in memory_builders(llvm, intr, memref, vector) if "alignment" in sig.parameters
])
def test_alignment_rejected_before_emission(key, fn, sig):
    args, kwargs = fixture(key, fn)
    call = sig.bind(None, *args, **kwargs)
    for alignment in (0, 3, -1):
        b = OpBuilder()
        call.arguments.update(builder=b, alignment=alignment)
        with pytest.raises(ValueError, match="alignment"):
            fn(*call.args, **call.kwargs)
        assert not b.lines and not b.counts


@pytest.mark.parametrize("key,fn,sig", [
    pytest.param(key, fn, sig, id=key)
    for key, fn, sig in memory_builders(intr)
    if ("mask_type" in sig.parameters and fn is not intr.ptrmask) or fn is intr.vp_merge
])
def test_native_mask_matches_data_lanes(key, fn, sig):
    args, kwargs = fixture(key, fn)
    call = sig.bind(None, *args, **kwargs)
    operand = "condition" if fn is intr.vp_merge else "mask"
    # A differently formatted declaration must reach both MLIR and the native translator.
    call.arguments[operand + "_type"] = "vector<4x i1>"
    with ir.Context():
        record = exercise(fn, call.args[1:], call.kwargs, key)
    assert "vector<4x i1>" in record["ir"][0]
    for ty in ("vector<3xi1>", "vector<[4]xi1>", "vector<4xi32>"):
        b = OpBuilder()
        call.arguments["builder"] = b
        call.arguments[operand] = Value("%bad", ty)
        call.arguments[operand + "_type"] = ty
        with pytest.raises(TypeError, match="mask"):
            fn(*call.args, **call.kwargs)
        assert not b.lines and not b.counts


@pytest.mark.parametrize("fn,args,types", [
    (intr.is_fpclass, ("%x", 3, V, "vector<4x i1>"), {"%x": V}),
    (intr.matrix_transpose, ("%x", 2, 2, "vector< 4xf32>", V), {"%x": V}),
    (intr.matrix_transpose, ("%x", 2, 2, V, "vector<4x f32>"), {"%x": V}),
    (intr.vector_interleave2, ("%x", "%y", V, "vector< 8xf32>"), {"%x": V, "%y": V}),
    (intr.vector_repeat, ("%x", I, "vector < [ 4 ] x i32>"), {"%x": I}),
    (intr.vector_deinterleave2, ("%x", I, "!llvm.struct< (vector< 2xi32>, vector<02xi32>) >"), {"%x": I}),
])
def test_native_vector_spelling(fn, args, types):
    b = OpBuilder()
    result = fn(b, *args)
    assert result.ty == args[-1]
    with ir.Context():
        assert verify(b.lines, types) == [str(ir.Type.parse(args[-1]))]
    assert not translate(b.lines, types, "llvm_intrinsics." + fn.__name__)


def test_scatter_preserves_tensor_result():
    b = OpBuilder()
    args = (["%i"], ("%idx", INDEX), ("%mask", MASK), ("%v", V))
    tensor = "tensor <4xf32>"
    result_type = "tensor< 4xf32>"
    out = vector.scatter(b, ("%base", tensor), *args, result_type=result_type)
    assert out.ty == result_type and b.lines[0].endswith(" -> " + result_type)
    verified(b, {"%i": index, "%idx": INDEX, "%mask": MASK, "%v": V, "%base": tensor})
    reject(vector.scatter, ("%base", tensor), *args)
    reject(vector.scatter, B, *args, result_type=result_type)


def test_tmem_vectors_have_fixed_lanes():
    shape = "shape_32x32b"
    scalable = "vector <[ 16 ]xi32>"
    reject(nvvm.tcgen05_ld, "%p", shape, scalable)
    reject(nvvm.tcgen05_ld_red, "min", "%p", shape, scalable)
    reject(nvvm.tcgen05_st, "%p", "%x", shape, scalable)

    b = OpBuilder()
    ty = "vector< 16xi32>"
    x = nvvm.tcgen05_ld(b, "%p", shape, ty)
    data, red = nvvm.tcgen05_ld_red(b, "min", "%p", shape, ty)
    assert (x.ty, data.ty, red.ty) == (ty, ty, int32)
    nvvm.tcgen05_st(b, "%p", x, shape, ty)
    verified(b, {"%p": nvvm.TMEM})


@pytest.mark.parametrize("fn,src,dst", [
    (nvgpu.extf, "vector<2xf16>", "vector<2xf32>"),
    (nvgpu.truncf, "vector<2xf32>", "vector<2xf16>"),
])
def test_cast_preserves_scalable_dimensions(fn, src, dst):
    reject(fn, "%x", src.replace("<2", " <[ 2 ]"), dst)
    reject(fn, "%x", src, dst.replace("2", "[2]", 1))
    b = OpBuilder()
    assert fn(b, "%x", src, dst).ty == dst
    verified(b, {"%x": src})


@pytest.mark.parametrize("name", ["sadd", "uadd", "ssub", "usub", "smul", "umul"])
def test_vector_overflow_flag_used_as_mask(name):
    b = OpBuilder()
    result = getattr(intr, name + "_with_overflow")(b, "%x", "%y", "vector <4xi32>")
    flag = llvm.extractvalue(b, result, [1], result.ty)
    llvm.xor(b, flag, "%mask", MASK)
    types = {"%x": I, "%y": I, "%mask": MASK}
    with ir.Context():
        assert ir.Type.parse(flag.ty) == ir.Type.parse(MASK)
        verify(b.lines, types)
    assert translate(b.lines, types) == ""
