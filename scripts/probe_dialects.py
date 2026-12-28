"""Representative builder fixtures for audit_dialects.py --probe. No GPU execution."""

import importlib
import inspect
import re
import subprocess
from pathlib import Path

from mlir import ir

if __package__:
    from . import dialect_fixtures
else:
    import dialect_fixtures

from aic.core.dtypes import bfloat16, float8_e4m3fn, float8_e8m0fnu, float16, float32, float64, index, int1, int8, int16, int32, int64
from aic.core.ir.builder import OpBuilder, Value

V = "vector<4xf32>"
M = "memref<4xf32>"
T = "tensor<4xf32>"
P = "!llvm.ptr"
X, Y, Z, W = "%x", "%y", "%z", "%w"

# Names are distinct so each position can be mutated independently.
CASES = {
    "bufferization.to_tensor": ((X, M), T),
    "bufferization.materialize_in_destination": ((X, T), (Y, M)),
    "builtin.unrealized_conversion_cast": ([(X, int32)], [float32]),
    "tensor.extract": ((X, T), [Y]),
    "tensor.empty": (T,),
    "tensor.extract_slice": ((X, T), [0], [2], "tensor<2xf32>"),
    "tensor.reshape": ((X, "tensor<2x2xf32>"), [[0, 1]], T),
    "linalg.fill": (Value(X, float32), (Y, T)),
    "linalg.matmul": tuple((v, "tensor<2x2xf32>") for v in (X, Y, Z)),
    "arith.cast": (X, int64),
    "arith.scaling_extf": (X, Y, float8_e4m3fn, float8_e8m0fnu, float32),
    "arith.scaling_truncf": (X, Y, float32, float8_e8m0fnu, float8_e4m3fn),
    "math.clampf": (X, Y, Z),
    "llvm.insertvalue": (X, Y, [0], "!llvm.struct<(i32, f32)>"),
    "llvm_intrinsics.assume": (X,),
    "llvm_intrinsics.expect": (X, Y),
    "llvm_intrinsics.expect_with_probability": (X, Y, "5.000000e-01"),
    "llvm_intrinsics.ssa_copy": (X, int32),
    "llvm_intrinsics.fake_use": ([(X, int32)],),
    "llvm_intrinsics.vp_merge": (X, Y, Z, W, "vector<4xi1>", V),
    "llvm_intrinsics.experimental_vp_strided_load": (X, Y, Z, W, "vector<4xi1>", V),
    "llvm_intrinsics.experimental_vp_strided_store": (X, Y, Z, W, "%len", V, "vector<4xi1>"),
    "llvm_intrinsics.matrix_transpose": (X, 2, 2, V, V),
    "llvm_intrinsics.matrix_multiply": (X, Y, 2, 2, 2, V, V, V),
    "llvm_intrinsics.matrix_column_major_load": (X, Y, 2, 2, V),
    "llvm_intrinsics.matrix_column_major_store": (X, Y, Z, 2, 2, V),
    "llvm_intrinsics.masked_expandload": (X, Y, Z, "vector<4xi1>", V),
    "gpu.printf": ("value", [(X, int32)]),
    "gpu.set_default_device": (X,),
    "gpu.create_dn_tensor": ((X, M), [Y]),
    "gpu.destroy_dn_tensor": (X,),
    "gpu.destroy_sp_mat": (X,),
    "gpu.spgemm_destroy_descr": (X,),
    "gpu.spmat_get_size": (X,),
    "gpu.spmv": (X, Y, Z, (W, M), float32),
    "gpu.spmm": (X, Y, Z, [(W, M)], float32),
    "gpu.sddmm": (X, Y, Z, (W, M), float32),
    "memref.realloc": ((X, M), "memref<8xf32>"),
    "memref.subview": ((X, M), [0], [2], [1], "memref<2xf32>"),
    "memref.generic_atomic_rmw": ((X, M), [Y], lambda b, v: v),
    "memref.expand_shape": ((X, M), [[0, 1]], [2, 2], "memref<2x2xf32>"),
    "memref.collapse_shape": ((X, "memref<2x2xf32>"), [[0, 1]], M),
    "memref.dma_wait": ((X, "memref<4xi32>"), [Y], Z),
    "vector.vscale": (),
    "vector.step": ("vector<4xindex>",),
    "vector.constant_mask": ([2], "vector<4xi1>"),
    "vector.create_mask": ([X], "vector<4xi1>"),
    "vector.transpose": (X, [1, 0], "vector<2x2xf32>", "vector<2x2xf32>"),
    "vector.scan": ("add", X, Y, 1, True, "vector<2x4xf32>", "vector<2xf32>"),
    "vector.outerproduct": (X, Y, V, V),
    "vector.multi_reduction": ("add", X, Y, [0], V, float32),
    "vector.extract_strided_slice": (X, [1], [2], [1], V, "vector<2xf32>"),
    "vector.insert_strided_slice": (X, Y, [0], [1], "vector<2xf32>", V),
    "vector.transfer_read": ((X, M), [Y], Z, V),
    "vector.transfer_write": (X, (Y, M), [Z], V),
    "vector.print_": (X, V),
    "nvvm.mbarrier_try_wait_parity": (X, Y, Z),
    "nvvm.store_async_global": (X, Y, "gpu"),
    "nvvm.store_async_shared": (X, Y, Z),
    "nvvm.cp_async_bulk_tensor_reduce": (X, Y, [Z], "add"),
    "nvvm.memory_barrier": ("cta",),
    "nvvm.tcgen05_st": (X, Y, "shape_32x32b", "vector<16xi32>"),
    "nvvm.tcgen05_mma_sp": (X, Y, Z, W, "%pred", "%metadata", float16, "cta_1"),
    "llvm.fneg": (X,),
    "llvm.mlir_constant": ("1 : i32", int32),
    "llvm.extractvalue": (X, [0], "!llvm.struct<(i32, f32)>"),
    "llvm.fence": ("seq_cst",),
    "llvm.inline_asm": ("", "r", [X], [int32]),
    "llvm_intrinsics.experimental_constrained_fcmp": ("oeq", X, Y),
    "llvm_intrinsics.experimental_constrained_fcmps": ("oeq", X, Y),
    "llvm_intrinsics.invariant_start": (4, X),
    "llvm_intrinsics.invariant_end": (X, 4, Y),
    "llvm_intrinsics.memcpy_inline": (X, Y, 4),
    "llvm_intrinsics.memset_inline": (X, Y, 4),
    "llvm_intrinsics.vector_repeat": (X, "vector<4xi32>", "vector<[4]xi32>"),
    "llvm_intrinsics.get_active_lane_mask": (X, Y, "vector<4xi1>"),
    "llvm_intrinsics.vector_deinterleave2": (X, "vector<4xi32>", "!llvm.struct<(vector<2xi32>, vector<2xi32>)>"),
    "llvm_intrinsics.vector_interleave2": (X, Y, V, "vector<8xf32>"),
    "gpu.host_register": (X, "memref<*xf32>"),
    "gpu.host_unregister": (X, "memref<*xf32>"),
    "gpu.subgroup_mma_constant_matrix": (X, '!gpu.mma_matrix<16x16xf16, "AOp">'),
    "scf.while_": ([(X, int1)], lambda b, a: (a, a), lambda b, a: a, [int1]),
    "memref.view": ((X, "memref<16xi8>"), Y, [], M),
    "memref.reinterpret_cast": ((X, M), 0, [4], [1], M),
    "memref.alloca_scope": (lambda b: None,),
    "nvgpu.device_async_copy": (X, [Y], Z, [W], 4, M, "memref<4xf32, 3>"),
    "nvvm.shfl_sync": ("idx", X, Y, Z, W),
    "nvvm.redux_sync": ("add", X, Y),
    "nvvm.griddepcontrol": ("wait",),
    "nvvm.fence_proxy": ("alias",),
    "nvvm.clusterlaunchcontrol_try_cancel": (X, Y),
    "nvvm.stmatrix": (X, [Y], "row", (8, 8), "b16"),
    "nvvm.fence_proxy_acquire": ("gpu", X, Y),
    "nvvm.prefetch_valid_addr": ("L1", X),
    "nvvm.ldmatrix": (X, 1, "row", (8, 8), "b16", int32),
    "nvvm.tcgen05_cp": (X, Y, "shape_128x256b"),
    "nvvm.tcgen05_fence": ("before",),
    "nvvm.tcgen05_wait": ("load",),
    "nvvm.tcgen05_ld": (X, "shape_32x32b", "vector<16xi32>"),
    "nvvm.tcgen05_mma": (X, Y, Z, W, "%pred", float16, "cta_1"),
    "nvvm.tcgen05_mma_block_scale": (X, Y, Z, W, "%pred", "%sa", "%sb", "mxf8f6f4", "cta_1"),
    "nvvm.cp_async_wait_group": (0,),
    "nvvm.cp_async_bulk_wait_group": (0,),
    "nvvm.cp_async_shared_global": (X, Y, 16, "ca"),
    "nvvm.cp_async_bulk_shared_cluster_global": (X, Y, Z, W),
    "nvvm.cp_async_bulk_shared_cluster_shared_cta": (X, Y, Z, W),
    "nvvm.cp_async_bulk_tensor_global_shared_cta": (X, Y, [Z, W]),
    "nvvm.cp_async_bulk_tensor_shared_cluster_global": (X, Y, Z, [W]),
    "nvvm.cp_async_bulk_tensor_prefetch": (X, [Y]),
    "linalg.transpose": ((X, T), (Y, T), [0]),
    "llvm.load": (X, int32, "!llvm.ptr<3>"),
    "llvm.store": (X, Y, int32),
    "llvm.atomicrmw": ("add", X, Y, "monotonic", int32),
    "llvm.cmpxchg": (X, Y, Z, "monotonic", "monotonic", int32),
    "llvm.getelementptr": (X, [(Y, int32)], int32),
    "llvm.alloca": (X, int32),
    "llvm.extractelement": (X, Y, V),
    "llvm.insertelement": (X, Y, Z, V),
    "llvm.shufflevector": (X, Y, [0, 5], V),
    "llvm.select": (X, Y, Z, int32),
    "llvm.freeze": (X, int32),
    "llvm.icmp": ("eq", X, Y),
    "llvm.fcmp": ("oeq", X, Y),
    "arith.cmpi": ("eq", X, Y, int32),
    "arith.cmpf": ("oeq", X, Y),
    "arith.select": (X, Y, Z),
    "arith.const": (1, "vector<2xi32>"),
    "gpu.shuffle": ("xor", X, Y, Z),
    "gpu.rotate": (X, 1, 32),
    "gpu.subgroup_reduce": ("add", X),
    "gpu.all_reduce": (X, int32, "add"),
    "gpu.ballot": (X,),
    "gpu.subgroup_broadcast": (X, "first_active_lane", int32),
    "gpu.alloc": (M,),
    "gpu.dealloc": ((X, M),),
    "gpu.memcpy": ((X, M), (Y, M)),
    "gpu.memset": ((X, M), (Y, float32)),
    "scf.if_": (X, lambda b: None),
    "scf.for_": (X, Y, Z, lambda b, i: None),
    "scf.index_switch": (X, [1], [lambda b: None], lambda b: None),
    "memref.alloc": (M,),
    "memref.alloca": (M,),
    "memref.dealloc": ((X, M),),
    "memref.copy": ((X, M), (Y, M)),
    "memref.prefetch": ((X, M), [Y]),
    "memref.rank": ((X, M),),
    "memref.dim": ((X, M), Y),
    "memref.load": ((X, M), [Y]),
    "memref.store": (X, (Y, M), [Z]),
    "memref.atomic_rmw": ("addf", (X, float32), (Y, M), [Z]),
    "memref.cast": ((X, M), "memref<?xf32>"),
    "memref.memory_space_cast": ((X, M), "memref<4xf32, 3>"),
    "memref.extract_aligned_pointer_as_index": ((X, M),),
    "memref.extract_strided_metadata": ((X, M), "memref<f32>"),
    "memref.assume_alignment": ((X, M), 16),
    "memref.distinct_objects": ([(X, M), (Y, M)],),
    "vector.broadcast": (X, float32, V),
    "vector.bitcast": (X, V, "vector<2xi64>"),
    "vector.shape_cast": (X, V, "vector<2x2xf32>"),
    "vector.load": ((X, M), [Y], V),
    "vector.store": (X, (Y, M), [Z], V),
    "vector.extract": (X, [1], V, float32),
    "vector.insert": (X, Y, [1], float32, V),
    "vector.reduction": ("add", X, V, float32),
    "vector.shuffle": (X, Y, [0, 5], V),
    "vector.fma": (X, Y, Z, V),
    "vector.interleave": (X, Y, V, "vector<8xf32>"),
    "vector.deinterleave": (X, V, "vector<2xf32>"),
    "vector.from_elements": ([X, Y, Z, W], V),
    "vector.to_elements": (X, V),
    "nvgpu.extf": (X, "vector<2xf16>", "vector<2xf32>"),
    "nvgpu.truncf": (X, "vector<2xf32>", "vector<2xf16>"),
    "nvgpu.device_async_create_group": ([X],),
    "nvgpu.device_async_wait": (X,),
    "nvgpu.ldmatrix": (X, [Y, Z], "memref<8x8xf16, 3>", "vector<1x2xf16>", 1),
    "nvvm.fma": (X, Y, Z, "rn"),
    "nvvm.sqrt": (X, "rn"),
    "nvvm.movmatrix": (X, (8, 8), "b16"),
    "nvvm.vote_sync": ("all", X, Y),
}
for name in ("maskedload", "maskedstore", "expandload", "compressstore"):
    CASES["vector." + name] = ((X, M), [Y], (Z, "vector<4xi1>"), (W, V)) + ((V,) if name.endswith("load") else ())
for name, (src, dst) in {
    "trunc trunci": (int64, int32), "sext zext extsi extui": (int8, int32),
    "fptrunc truncf": (float32, float16), "fpext extf": (float16, float32), "convertf": (float16, bfloat16),
    "fptosi fptoui bitcast": (float32, int32), "sitofp uitofp": (int32, float32),
    "inttoptr": (int64, P), "ptrtoaddr ptrtoint": (P, int64), "addrspacecast": (P, "!llvm.ptr<3>"),
    "index_cast index_castui": (index, int32),
}.items():
    for op in name.split():
        for module in ("llvm", "arith"):
            CASES[f"{module}.{op}"] = (X, src, dst)


for name in ("spmv", "spmm", "sddmm"):
    CASES[f"gpu.{name}_buffer_size"] = (X, Y, Z, float32)
for name in ("coo", "csr", "csc"):
    CASES[f"gpu.create_{name}"] = (X, Y, Z, ("%i", "memref<4xi32>"), ("%j", "memref<4xi32>"), (W, M))


def fixture(key, fn):
    # These conversions need distinct source and destination types even when
    # the MLIR parser accepts the same generic type in both positions.
    if key.startswith("llvm_intrinsics.experimental_constrained_"):
        name = key.removeprefix("llvm_intrinsics.experimental_constrained_")
        if name in ("fpext", "fptrunc"):
            return (X, float16, float32) if name == "fpext" else (X, float32, float16), {}
        if name in ("sitofp", "uitofp"):
            return (X, int32, float32), {}
        if name in ("fptoui", "fptosi", "lrint", "llrint", "lround", "llround"):
            return (X, float32, int32), {}
    if key.startswith("nvgpu.mbarrier_"):
        from aic.core.dialects.nvgpu import mbarrier_group_type
        operands = {"barriers": X, "mbar_id": Y, "count": Z, "token": Z, "txcount": Z,
                    "phase_parity": Z, "ticks": W, "barriers_type": mbarrier_group_type()}
        return (), {k: operands[k] for k in inspect.signature(fn).parameters if k in operands}
    if key == "nvvm.mma_sync":
        from aic.core.dialects import nvvm
        return (["%a0", "%a1", "%a2", "%a3"], ["%b0", "%b1"], ["%c0", "%c1", "%c2", "%c3"],
                int32, int32, float32, "!llvm.struct<(f32, f32, f32, f32)>", (16, 8, 8),
                nvvm.MMALayout.ROW, nvvm.MMALayout.COL), dict(a_ptx_type=nvvm.MMATypes.TF32, b_ptx_type=nvvm.MMATypes.TF32)
    if key == "llvm.call_intrinsic":
        return ("llvm.sqrt.f32", [X], [float32], [float32]), {}
    if key == "arith.all_of":
        return ([X, Y],), {}
    if key == "arith.cast":
        return CASES[key], {"src": int32}
    if key == "nvvm.tensormap_replace":
        return ("global_address", X), dict(new_value=Y, new_value_type=int64)
    if key == "nvvm.prefetch":
        return (X,), {"tensormap": True}
    if key == "nvvm.pmevent":
        return (), {"event_id": 1}
    if key in ("nvvm.convert_f32x2_to_f8x2", "nvvm.convert_bf16x2_to_f8x2"):
        return ((X, Y) if "f32x2" in key else (X,)), {"rnd": "rn", "sat": "satfinite"}
    if key == "nvvm.convert_float_to_tf32":
        return (X,), {"rnd": "rn"}
    if key in ("nvvm.convert_f32x2_to_bf16x2", "nvvm.convert_f32x2_to_f16x2", "nvvm.divf"):
        return (X, Y), {"rnd": "rn"}
    if key in dialect_fixtures.CASES:
        return dialect_fixtures.CASES[key], dialect_fixtures.OPTIONS.get(key, {})
    if key in CASES:
        return CASES[key], {}
    if key == "scf.parallel":
        return ([X], [Y], [Z], lambda b, iv: iv, [(W, index)], [lambda b, a, c: a]), {}
    if key == "nvgpu.rcp":
        return (X, V), {"approx": True, "ftz": True}
    module, name = key.split(".")
    if module not in ("arith", "math", "gpu", "llvm", "llvm_intrinsics", "nvvm"):
        return None
    if name in {"return_", "resume", "indirectbr", "unreachable", "terminator", "yield_", "landingpad"}:
        return None  # require a specific enclosing region
    # Only synthesize signatures made of known operand names and simple type parameters.
    params = list(inspect.signature(fn).parameters.values())[1:]
    operands = set(("x lhs rhs src arg value a b c base power shift ptr length size mask addr count n_cols "
                    "txcount taddr smem_desc n state_or_phase token handle vector evl start true_value false_value "
                    "mask_and_clamp thread_mask val offset predicate src_hi src_lo rbits dst data duration member_count "
                    "array_size exponent mask_and_clamp number_of_threads barrier_id arg_list").split())
    floating = name.startswith(("vector_reduce_f", "vp_reduce_f"))
    vt = V if floating else "vector<4xi32>"
    attrs = {"dimension": "x", "vector_type": vt, "mask_type": "vector<4xi1>", "ty": vt,
             "condition_type": "vector<4xi1>", "value_type": vt, "result_type": vt}
    args = {}
    for p in params:
        if p.default is not p.empty:
            continue
        if p.name in attrs:
            args[p.name] = attrs[p.name]
        elif p.name in operands:
            args[p.name] = "%" + p.name
        else:
            return None
    if module == "arith" and "ty" in inspect.signature(fn).parameters and inspect.signature(fn).parameters["ty"].default is None:
        args["ty"] = int32
    return (), args


def replace(obj, mapping):
    if isinstance(obj, dialect_fixtures.Local):
        return obj
    if isinstance(obj, (list, tuple)):
        return type(obj)(replace(x, mapping) for x in obj)
    if isinstance(obj, dict):
        return {k: replace(v, mapping) for k, v in obj.items()}
    if isinstance(obj, str) and obj.startswith("%"):
        return mapping(obj)
    return obj


def verify(lines, types, key=None):
    """Verify each operation in a legal parent and read only its own results."""
    context, target = dialect_fixtures.CONTEXT.get(key, (dialect_fixtures.FUNCTION, None))
    if key in dialect_fixtures.MODULE_OPS:
        context = "module { $op }"
    params = ", ".join(f"{name}: {ty}" for name, ty in types.items() if ty != "token")
    setup = []
    for name, ty in types.items():
        if ty == "token":
            setup.append(f"{name} = llvm.intr.coro.save %null : (!llvm.ptr) -> token")
    if setup:
        setup.insert(0, "%null = llvm.mlir.zero : !llvm.ptr")
    text = context.replace("$args", params).replace("$op", "\n".join([*setup, *lines]))
    mod = ir.Module.parse(text)
    if not mod.operation.verify():
        raise ValueError("operation verification failed")
    if target:
        def walk(op):
            yield op
            for region in op.regions:
                for block in region.blocks:
                    for child in block.operations:
                        yield from walk(child.operation)
        matches = [op for op in walk(mod.operation) if op.name == target]
        if len(matches) != 1:
            raise ValueError(f"expected one {target}, got {len(matches)}")
        ops = matches
    elif key in dialect_fixtures.MODULE_OPS:
        ops = [op.operation for op in mod.body.operations]
    else:
        block = mod.body.operations[0].regions[0].blocks[0]
        ops = [op.operation for op in list(block.operations)[len(setup):]]
    # MLIR Python operations borrow storage from mod. Consume them before returning.
    return [str(r.type) for op in ops for r in op.results]


def translate(lines, types, key=None):
    """Check overloaded intrinsics against the repository's native LLVM verifier."""
    bin_dir = Path(__file__).resolve().parents[1] / "build/bin"
    # Some intrinsics require provenance or constants unavailable as function parameters.
    types = dict(types)
    name = (key or "").removeprefix("llvm_intrinsics.")
    prelude, setup = "", []
    if name in ("lifetime_start", "lifetime_end"):
        types.pop("%ptr")
        setup = ["%one = llvm.mlir.constant(1 : i64) : i64", "%ptr = llvm.alloca %one x i8 : (i64) -> !llvm.ptr"]
    elif name == "threadlocal_address":
        types.pop("%x")
        prelude = "llvm.mlir.global internal thread_local @tls(0 : i32) : i32"
        setup = ["%x = llvm.mlir.addressof @tls : !llvm.ptr"]
    elif name == "coro_id":
        types.pop("%x")
        setup = ["%x = llvm.mlir.constant(0 : i32) : i32"]
        for arg in ("%y", "%z", "%w"):
            types.pop(arg)
            setup.append(f"{arg} = llvm.mlir.zero : !llvm.ptr")
    elif "token" in types.values():
        token = next(k for k, ty in types.items() if ty == "token")
        types.pop(token)
        setup = ["%null = llvm.mlir.zero : !llvm.ptr"]
        if name == "coro_end":
            types.pop("%y")
            setup.append("%y = llvm.mlir.constant(false) : i1")
        if name in ("coro_suspend", "coro_end"):
            setup.append(f"{token} = llvm.intr.coro.save %null : (!llvm.ptr) -> token")
        else:
            setup += ["%align = llvm.mlir.constant(0 : i32) : i32",
                      f"{token} = llvm.intr.coro.id %align, %null, %null, %null : (i32, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> token"]
    params = ", ".join(f"{n}: {ty}" for n, ty in types.items())
    if name == "vastart":
        params += ", ..."
    text = f"module {{ {prelude} llvm.func @test({params}) {{\n" + "\n".join([*setup, *lines]) + "\nllvm.return\n} }"
    for cmd in ([str(bin_dir / "mlir-translate"), "--mlir-to-llvmir"],
                [str(bin_dir / "opt"), "-passes=verify", "-disable-output", "-"]):
        run = subprocess.run(cmd, input=text, text=True, capture_output=True, timeout=15)
        if run.returncode:
            return Path(cmd[0]).name + ": " + (run.stderr[:500] or f"error {run.returncode}")
        text = run.stdout
    return ""


def diagnostic(exc):
    """Keep the upstream reason for review, independent of the fixture's source location."""
    return re.sub(r'^error: "-":\d+:\d+: ', '', str(exc).splitlines()[1]).replace("\t", " ")


def variants(ty):
    """Change one dimension, scalability or element without changing rank."""
    if not isinstance(ty, str) or not re.match(r"(vector|tensor|memref)<[0-9]+x", ty):
        return
    yield "first", re.sub(r"<([0-9]+)x", lambda m: f"<{int(m[1])+1}x", ty, count=1)
    m = re.fullmatch(r"(vector|tensor|memref)<((?:[0-9]+x)+)(f32|i32|i1|f16|i8|i64)>", ty)
    if not m:
        return
    for elem in (float16, float32, float64, int8, int16, int32, int64, int1):
        if elem != m[3]:
            yield elem, ty[:m.start(3)] + elem + ">"
    if m[2].count("x") > 1:
        yield "last", re.sub(r"[0-9]+x(?=[fi])", "7x", ty)
    elif m[1] == "vector":
        yield "scalable", f"vector<[{m[2][:-1]}]x{m[3]}>"


def shape_trials(fn, args, kwargs, key, types):
    """Vary an explicit declaration together with its SSA inputs, including default types."""
    bound = inspect.signature(fn).bind(None, *args, **kwargs)
    bound.apply_defaults()
    bound.arguments.pop("builder")
    for field, ty in bound.arguments.items():
        for label, new in variants(ty):
            if new == ty:
                continue
            original = str(ir.Type.parse(ty))
            changed = {n: new if t == original else t for n, t in types.items()}
            inputs = replace({**bound.arguments, field: new}, lambda n: Value(n, changed[n]))
            b = OpBuilder()
            try:
                fn(b, **inputs)
            except (TypeError, ValueError):
                if b.lines or b.counts or b.has_definitions():
                    raise ValueError(f"{field} rejected after partial emission")
                status = "builder"
            else:
                try:
                    verify(b.lines, changed, key)
                except ir.MLIRError as exc:
                    reason = diagnostic(exc)
                    if "undeclared" in reason or "unknown operation" in reason:
                        raise
                    status = "mlir: " + reason
                else:
                    if key and key.startswith("llvm_intrinsics."):
                        error = translate(b.lines, changed, key)
                        if error:
                            raise ValueError(f"{field}: {error}")
                    status = "pass"
            yield f"{field}.{label}", status


def check_results(lines, values):
    """MLIR result types alone cannot detect swapped results of the same type."""
    names = [name for line in lines if line.startswith("%") and " = " in line
             for name in line.split(" = ", 1)[0].split(", ")]
    if list(values) != names:
        raise ValueError(f"returned SSA names {values} differ from definitions {names}")


def exercise(fn, args, kwargs, key=None):
    # Obtain argument types from parser diagnostics, then require an independently verified
    # typed baseline. A failed fixture never counts as an operand validation finding.
    types = {}
    replace((args, kwargs), lambda n: types.setdefault(n, "i37"))
    raw = OpBuilder()
    raw.reserve(["%r1"])
    fn(raw, *args, **kwargs)
    for _ in range(len(types) + 1):
        try:
            verify(raw.lines, types, key)
            break
        except ir.MLIRError as exc:
            match = re.search(r"use of value '(%\w+)' expects different type than prior uses: '([^']+)' vs 'i37'", str(exc))
            if not match or match[1] not in types or types[match[1]] != "i37":
                raise
            types[match[1]] = match[2]
    if "i37" in types.values():
        raise ValueError("undetermined or unused input")

    def emit(builder, inputs):
        a, kw = replace((args, kwargs), lambda n: Value(n, inputs[n]))
        return fn(builder, *a, **kw)

    b = OpBuilder()
    result = emit(b, types)
    if not b.lines:
        raise ValueError("fixture emitted no operation")
    # The raw-name and typed calls must agree even with a reserved result name.
    def normalized(lines):
        return re.sub(r"%r[0-9]+\b", "%result", "\n".join(lines))

    if re.search(r"%r1\b", "\n".join(raw.lines)) or normalized(raw.lines) != normalized(b.lines):
        raise ValueError("reserved name collision or different assembly for typed SSA operands")
    expected = verify(b.lines, types, key)
    if fn.__module__.endswith(".llvm_intrinsics"):
        baseline_error = translate(b.lines, types, key)
        if baseline_error:
            raise ValueError("native baseline failed: " + baseline_error)
    values = result if isinstance(result, (tuple, list)) else (() if result is None else (result,))
    check_results(b.lines, values)
    actual = [getattr(v, "ty", None) for v in values]
    outcome = "void" if not expected else "typed"
    if len(actual) != len(expected):
        outcome = "arity-review"
    elif None in actual:
        outcome = "raw"
    elif actual != expected:
        # MLIR prints canonical types. Compare in the active context without rewriting
        # the emitted assembly or the declarations on the returned SSA values.
        actual = [t if t == e else str(ir.Type.parse(t)) for t, e in zip(actual, expected, strict=True)]
        if actual != expected:
            outcome = "type-review"
    record = dict(types=types, ir=b.lines, expected=expected, actual=actual, result=outcome, mutations={})
    for name in types:
        bad = dict(types, **{name: "i37"})
        attempt = OpBuilder()
        try:
            emit(attempt, bad)
        except (TypeError, ValueError):
            status = "partial" if attempt.lines or attempt.has_definitions() else "builder"
        else:
            try:
                verify(attempt.lines, bad, key)
                status = "accepted-valid"
            except ir.MLIRError as exc:
                reason = diagnostic(exc)
                conflict = f"use of value '{name}' expects different type" in reason
                fill = key == "linalg.fill" and "expected fill value type ('i37')" in reason
                status = "mlir" if (conflict or fill) and "i37" in reason else "review"
        record["mutations"][name] = status
    # Independently change a uniform scalar signature, including its declaration.
    # A change accepted by MLIR can still fail LLVM intrinsic overload resolution.
    param = inspect.signature(fn).parameters.get("ty")
    if param and param.default in (float32, int32) and set(types.values()) == {param.default}:
        alt = int32 if param.default == float32 else float32
        changed = dict.fromkeys(types, alt)
        a, kw = replace((args, kwargs), lambda n: Value(n, alt))
        attempt = OpBuilder()
        try:
            fn(attempt, *a, **dict(kw, ty=alt))
        except (TypeError, ValueError):
            record["family"] = "partial" if attempt.lines or attempt.has_definitions() else "builder"
        else:
            try:
                verify(attempt.lines, changed, key)
                record["family"] = "mlir-pass"
                if fn.__name__.startswith("experimental_constrained_"):
                    error = translate(attempt.lines, changed)
                    if error:
                        record["family"] = "native-review"
                        record["family_error"] = error.splitlines()[0]
                        if "expected any fp or fp vector" in error:
                            record["family"] = "llvm"
            except ir.MLIRError as exc:
                record["family"] = "mlir"
                record["family_error"] = diagnostic(exc)
    trials = dict(shape_trials(fn, args, kwargs, key, types))
    if trials:
        record["variants"] = trials
    return record


def check_bindings(fn, sample, key, baseline):
    """Verify a preassigned result and equivalent builtin type spellings against the same MLIR results."""
    from aic.core.dialects.scf import RegionBuilder

    types, expected = baseline["types"], baseline["expected"]
    args, kwargs = replace(sample, lambda name: Value(name, types[name]))
    names = tuple(f"%bound{i}" for i in range(len(expected)))

    def check(args, kwargs, label):
        owner = RegionBuilder()
        owner.reserve(["%r1", "%arg1"])
        result = fn(owner.bind(*names), *args, **kwargs)
        values = result if isinstance(result, (tuple, list)) else (() if result is None else (result,))
        if tuple(values) != names or verify(owner.lines, types, key) != expected:
            raise ValueError(f"{label}: wrong bound names or MLIR result types")
        if [str(ir.Type.parse(v.ty)) for v in values] != expected:
            raise ValueError(f"{label}: incorrect result metadata")

    check(args, kwargs, key)
    bound = inspect.signature(fn).bind(None, *args, **kwargs)
    bound.apply_defaults()
    bound.arguments.pop("builder")
    for field, ty in bound.arguments.items():
        if not isinstance(ty, str) or not ty.startswith(("vector<", "memref<", "tensor<")):
            continue
        if not any(ty in line for line in baseline["ir"]):
            continue
        for sep in (" <", "< "):
            spelling = ty.replace("<", sep, 1)
            check((), {**bound.arguments, field: spelling}, f"{key}.{field}={spelling}")


def probe(rows):
    records = {}
    from aic.core.dialects.compute import register_dialect
    with ir.Context() as ctx:
        register_dialect(ctx)
        for key, row in rows.items():
            if row[0] != "builder":
                continue
            module, name = key.split(".")
            fn = getattr(importlib.import_module("aic.core.dialects." + module), name)
            sample = fixture(key, fn)
            if sample is None:
                continue
            try:
                records[key] = exercise(fn, *sample, key=key)
                check_bindings(fn, sample, key, records[key])
            except (ir.MLIRError, TypeError, ValueError, IndexError, AttributeError) as exc:
                records[key] = {"fixture_error": str(exc)[:400]}
    return records


def structure():
    """Fail on a lost dependency, invalid scope or late rejection."""
    from aic.core.dialects import arith, gpu, llvm, scf, vector

    def rejected(name, emit, setup=None):
        b = scf.RegionBuilder()
        if setup:
            setup(b)
        before = b.lines.copy()
        try:
            emit(b)
        except (ValueError, TypeError) as exc:
            if b.lines != before:
                raise AssertionError(f"{name} emitted partial IR") from exc
            print(name, "builder rejected", exc)
        else:
            raise AssertionError(f"{name} accepted invalid input: {b.lines}")

    dims = ["%n"] * 3
    token = Value("%t", gpu.ASYNC_TOKEN)
    with ir.Context():
        b = scf.RegionBuilder()
        arith.const(b.bind("%r1"), 1, int32)
        arith.const(b, 2, int32)
        verify(b.lines, {})
        print("bind MLIR accepted", b.lines)
        b = OpBuilder()
        gpu.launch(b, dims, dims, lambda *_: None, async_=True, async_dependencies=[token])
        verify(b.lines, {"%n": index, "%t": gpu.ASYNC_TOKEN})
        if "async [%t]" not in b.lines[0]:
            raise AssertionError("gpu.launch lost dependency")
        print("gpu.launch async MLIR accepted", b.lines[0])

    rejected("auto then bind", lambda b: b.bind("%r1"), lambda b: arith.const(b, 1, int32))
    rejected("repeat bind", lambda b: b.bind("%r1"), lambda b: arith.const(b.bind("%r1"), 1, int32))
    rejected("index_switch", lambda b: scf.index_switch(b, "%i", [1, 2], [lambda _: None], lambda _: None))
    bad = Value("%i", float32)
    rejected("gpu.launch dependencies", lambda b: gpu.launch(b, dims, dims, lambda *_: None, async_dependencies=[token]))
    for emit in (llvm.mlir_global_ctors, llvm.mlir_global_dtors):
        emit(OpBuilder(), ["f"], [1])
        rejected(emit.__name__, lambda b: emit(b, ["f"], [1], data=[]))
    mask = Value("%mask", "vector<4xi32>")
    with ir.Context():
        for emit, types, operand in (
            (lambda b: gpu.launch(b, [bad] * 3, dims, lambda *_: None), {"%i": float32, "%n": index}, "%i"),
            (lambda b: llvm.call(b, bad, [], []), {"%i": float32}, "%i"),
            (lambda b: vector.transfer_read(b, (X, M), [Y], Z, V, mask),
             {X: M, Y: index, Z: float32, "%mask": mask.ty}, "%mask"),
            (lambda b: vector.transfer_write(b, X, (Y, M), [Z], V, mask),
             {X: V, Y: M, Z: index, "%mask": mask.ty}, "%mask"),
        ):
            b = OpBuilder()
            emit(b)
            try:
                verify(b.lines, types)
            except ir.MLIRError as exc:
                if f"use of value '{operand}' expects different type" not in diagnostic(exc):
                    raise
            else:
                raise AssertionError(f"missing type conflict for {operand}: {b.lines}")
