"""Additional samples and enclosing regions for the dialect interface audit."""

from aic.core.dialects import llvm, nvgpu, vector
from aic.core.dtypes import float16, float32, float64, int32
from aic.core.ir.builder import Value

class Local(Value):
    """Operand defined inside a fixture region, not a mutable function argument."""


X, Y, Z, W = "%x", "%y", "%z", "%w"
M, V, I = "memref<4xf32>", "vector<4xf32>", "memref<4xi32>"
MASK = "vector<4xi1>"
PTRS = "vector<4x!llvm.ptr>"
MAP = "affine_map<(d0) -> (d0)>"
MT = "memref<16x16xf16>"
A, B, C = [f'!gpu.mma_matrix<16x16xf16, "{role}Op">' for role in "ABC"]
SM = "memref<64x64xf16, 3>"
DESC = nvgpu.tensormap_descriptor_type(SM, swizzle="swizzle_128b")
GROUP = nvgpu.mbarrier_group_type()
ACC = nvgpu.warpgroup_accumulator_type("vector<64x64xf32>")
WA = nvgpu.warpgroup_descriptor_type("memref<64x16xf16, 3>")
WB = nvgpu.warpgroup_descriptor_type("memref<16x64xf16, 3>")
MMA = (X, Y, Z, W, "%pred")
SCALE = ("%sa", "%sb")
DIMS = [X, Y, Z]


def empty(*args):
    return None


def masked_body(region):
    vector.reduction(region, "add", "%data", V, float32)


CASES = {
    "gpu.launch": (DIMS, ["%u", "%v", "%w"], empty),
    "gpu.warp_execute_on_lane_0": (X, 32, empty),
    "gpu.create_coo_aos": (X, Y, Z, ("%i", I), (W, M)),
    "gpu.create_bsr": (X, Y, Z, "%row", "%col", ("%i", I), ("%j", I), (W, M)),
    "gpu.create_2to4_spmat": (X, Y, (Z, M)),
    "gpu.set_csr_pointers": (X, (Y, I), (Z, I), (W, M)),
    "gpu.spgemm_copy": (X, Y, Z, W, float32),
    "gpu.spgemm_work_estimation_or_compute": ("COMPUTE", X, Y, Z, W, "%sz", ("%buffer", M), float32),
    "gpu.subgroup_mma_load_matrix": ((X, MT), [Y, Z], 16, A),
    "gpu.subgroup_mma_store_matrix": ((X, C), (Y, MT), [Z, W], 16),
    "gpu.subgroup_mma_compute": (X, Y, Z, A, B, C),
    "gpu.subgroup_mma_elementwise": ("addf", [X, Y], [C, C], C),
    "gpu.subgroup_mma_extract_thread_local": (X, [Y], C, float16),
    "gpu.subgroup_mma_insert_thread_local": (X, Y, [Z], float16, C),
    "linalg.generic": ([(X, "tensor<4xf32>")], [(Y, "tensor<4xf32>")], [MAP, MAP], ["parallel"], lambda b, x, y: x),
    "llvm.call": (X, [Y], [int32], [int32]),
    "llvm.mlir_metadata_as_value": ('#llvm.md_string<"test">',),
    "llvm_intrinsics.is_fpclass": (X, 1),
    "llvm_intrinsics.annotation": (X, Y, Z, W),
    "llvm_intrinsics.ptr_annotation": (X, Y, Z, W, "%attr"),
    "llvm_intrinsics.var_annotation": (X, Y, Z, W, "%attr"),
    "llvm_intrinsics.threadlocal_address": (X,),
    "llvm_intrinsics.eh_typeid_for": (X,),
    "llvm_intrinsics.masked_gather": (X, Y, V, PTRS, MASK, Z),
    "llvm_intrinsics.masked_scatter": (X, Y, Z, V, MASK, PTRS),
    "llvm_intrinsics.vector_extract": (X, 0, V, "vector<2xf32>"),
    "llvm_intrinsics.vector_insert": (X, Y, 0, "vector<2xf32>", V),
    "llvm_intrinsics.ubsantrap": (1,),
    "llvm_intrinsics.vacopy": (X, Y),
    "llvm_intrinsics.coro_id": (X, Y, Z, W),
    "llvm_intrinsics.coro_alloc": (X,),
    "llvm_intrinsics.coro_begin": (X, Y),
    "llvm_intrinsics.coro_suspend": (X, Y),
    "llvm_intrinsics.coro_end": (X, Y, Z),
    "llvm_intrinsics.coro_free": (X, Y),
    "llvm_intrinsics.coro_promise": (X, Y, Z),
    "llvm_intrinsics.coro_await_suspend_void": (X, Y, Z),
    "llvm_intrinsics.coro_await_suspend_bool": (X, Y, Z),
    "llvm_intrinsics.coro_await_suspend_handle": (X, Y, Z),
    "memref.dma_start": ((X, M), [Y], (Z, "memref<4xf32, 1>"), [W], "%n", ("%tag", I), ["%i"]),
    "memref.reshape": ((X, M), (Y, "memref<2xindex>"), "memref<2x2xf32>"),
    "memref.transpose": ((X, M), [0], "memref<4xf32, strided<[1]>>"),
    "scf.execute_region": (empty,),
    "scf.forall": ([4], empty),
    "vector.type_cast": ((X, M), "memref<vector<4xf32>>"),
    "vector.scalable_extract": (X, 0, "vector<[8]xf32>", "vector<[4]xf32>"),
    "vector.scalable_insert": (X, Y, 0, "vector<[4]xf32>", "vector<[8]xf32>"),
    "vector.gather": ((X, M), [Y], (Z, "vector<4xindex>"), (W, MASK), ("%pass", V), V),
    "vector.scatter": ((X, M), [Y], (Z, "vector<4xindex>"), (W, MASK), ("%data", V)),
    "vector.contract": (X, Y, Z, V, V, float32, [MAP, MAP, "affine_map<(d0) -> ()>"], ["reduction"]),
    "nvgpu.mma_sync": (X, Y, Z, "vector<4x2xf16>", "vector<2x2xf16>", "vector<2x2xf32>", (16, 8, 16)),
    "nvgpu.mma_sp_sync": (X, Y, Z, W, "vector<4x2xf16>", "vector<4x2xf16>", "vector<2x2xf32>", (16, 8, 32)),
    "nvgpu.tma_create_descriptor": (X, [Y, Z], "memref<*xf16>", DESC),
    "nvgpu.tma_async_load": (X, [Y, Z], W, "%id", "%dst", DESC, GROUP, SM, ),
    "nvgpu.tma_async_store": (X, Y, [Z, W], SM, DESC),
    "nvgpu.tma_fence_descriptor": (X, DESC),
    "nvgpu.tma_prefetch_descriptor": (X, DESC),
    "nvgpu.warpgroup_generate_descriptor": (X, Y, SM, DESC, nvgpu.warpgroup_descriptor_type(SM)),
    "nvgpu.warpgroup_mma_init_accumulator": (ACC,),
    "nvgpu.warpgroup_mma": (X, Y, Z, WA, WB, ACC),
    "nvgpu.warpgroup_mma_store": (X, Y, ACC, "memref<64x64xf32, 3>"),
    "nvvm.barrier_reduction": ("popc", X),
    "nvvm.clusterlaunchcontrol_query_cancel": ("is_canceled", X),
    "nvvm.cp_async_bulk_tensor_global_shared_cta_override": (X, Y, Z, [W]),
    "nvvm.cp_async_bulk_tensor_reduce_override": (X, Y, Z, [W], "add"),
    "nvvm.dot_accumulate_2way": (X, "signed", Y, "signed", Z, False),
    "nvvm.dot_accumulate_4way": (X, "signed", Y, "signed", Z),
    "nvvm.fence_proxy_release": ("gpu",),
    "nvvm.fence_proxy_sync_restrict": ("acquire",),
    "nvvm.fence_sync_restrict": ("acquire",),
    "nvvm.inline_ptx": ("nop;",),
    "nvvm.match_sync": ("any", X, Y),
    "nvvm.prmt": ("f4e", X, Y),
    "nvvm.setmaxregister": ("increase", 64),
    "nvvm.tcgen05_ld_red": ("min", X, "shape_32x32b", "vector<16xi32>"),
    "nvvm.tcgen05_mma_smem_desc": (X, Y, Z, W, "%mode", "%swizzle"),
    "nvvm.tcgen05_mma_sp_block_scale": (*MMA, "%meta", *SCALE, "mxf8f6f4", "cta_1"),
    "nvvm.tcgen05_mma_ws": (*MMA, float16),
    "nvvm.tcgen05_mma_ws_sp": (*MMA, "%meta", float16),
    "nvvm.tcgen05_mma_decompress_b": (*MMA, "%meta", "cta_1"),
    "nvvm.tcgen05_mma_block_scale_decompress_b": (*MMA, *SCALE, "%meta", "cta_1"),
    "nvvm.wgmma_wait_group_sync_aligned": (0,),
}

def regs(prefix, count):
    return [f"%{prefix}{i}" for i in range(count)]


def struct(ty, n):
    return "!llvm.struct<(" + ", ".join([ty] * n) + ")>"


HALF = "vector<2xf16>"
SCALES = (regs("sa", 3), regs("sb", 3), int32, int32, float32, struct(float32, 4))
FORMAT = ("x1", "ue8m0", "mxf8f6f4")
FILE = '#llvm.di_file<"probe" in "/">'
VARIABLE = f'#llvm.di_local_variable<scope = {FILE}, name = "arg", file = {FILE}, line = 1>'
LABEL = f'#llvm.di_label<scope = {FILE}, name = "label", file = {FILE}, line = 1>'
SCOPE = '#llvm.alias_scope<id = distinct[0]<>, domain = #llvm.alias_scope_domain<id = distinct[1]<>>>'

CASES.update({
    "builtin.module": (empty,),
    "compute.compute": ("elementwise", "probe", [], [(X, "tensor<4xf32>")]),
    "func.func": ("f", [], []),
    "gpu.module": ("g", empty),
    "gpu.binary": ("bin", ['#gpu.object<#nvvm.target, "BLOB">']),
    "gpu.func": ("k", [], empty),
    "gpu.launch_func": ("@g::@k", DIMS, ["%u", "%v", "%w"]),
    "gpu.return_": (),
    "gpu.terminator": (),
    "gpu.yield_": (),
    "linalg.index": (0,),
    "linalg.yield_": ([Local("%elem", float32)],),
    "llvm.blockaddress": ("target", 1),
    "llvm.blocktag": (1,),
    "llvm.br": ("^out",),
    "llvm.comdat": ("c", [("sym", "any")]),
    "llvm.comdat_selector": ("sym", "any"),
    "llvm.cond_br": (X, "^out", "^other"),
    "llvm.dso_local_equivalent": ("target",),
    "llvm.func": ("f", []),
    "llvm.indirectbr": (X, [("^out", [])]),
    "llvm.invoke": ("@target", [], [], "^out", "^handler"),
    "llvm.landingpad": ("!llvm.struct<(ptr, i32)>", [], True),
    "llvm.linker_options": (["-lm"],),
    "llvm.mlir_addressof": ("target",),
    "llvm.mlir_alias": ("alias", int32, lambda b: llvm.mlir_addressof(b, "g")),
    "llvm.mlir_global": ("g", int32),
    "llvm.mlir_global_ctors": (["target"], [1]),
    "llvm.mlir_global_dtors": (["target"], [1]),
    "llvm.mlir_ifunc": ("indirect", "!llvm.func<void ()>", "resolve"),
    "llvm.module_flags": (['#llvm.mlir.module_flag<error, "probe", 1>'],),
    "llvm.named_metadata": ("probe", ['#llvm.md_node<#llvm.md_string<"a">>']),
    "llvm.resume": (Local("%pad", "!llvm.struct<(ptr, i32)>"), "!llvm.struct<(ptr, i32)>"),
    "llvm.return_": (),
    "llvm.switch": (X, int32, "^out", [(1, "^other", [])]),
    "llvm.unreachable": (),
    "llvm_intrinsics.dbg_declare": (X, VARIABLE),
    "llvm_intrinsics.dbg_value": (X, int32, VARIABLE),
    "llvm_intrinsics.dbg_label": (LABEL,),
    "llvm_intrinsics.experimental_noalias_scope_decl": (SCOPE,),
    "memref.alloca_scope_return": (),
    "memref.atomic_yield": ((X, float32),),
    "memref.global_": ("g", M),
    "memref.get_global": ("g", M),
    "nvvm.mma_sp_sync": (regs("a", 2), regs("b", 2), regs("c", 2), X, Y, HALF, HALF, HALF, struct(HALF, 2), (16, 8, 16)),
    "nvvm.mma_block_scale": (regs("a", 4), regs("b", 2), regs("c", 4), *SCALES, (16, 8, 32), *FORMAT),
    "nvvm.mma_sp_block_scale": (regs("a", 4), regs("b", 4), regs("c", 4), X, Y, *SCALES, (16, 8, 64), *FORMAT),
    "nvvm.sparse_compress": (X, Y, 2, "vector<8xi8>", int32, "vector<4xi8>"),
    "nvvm.sparse_decompress": (X, Y, 2, 4, int32, "vector<4xi8>", "vector<8xi8>"),
    "nvvm.wgmma_mma_async": (X, Y, Z, struct(float16, 4), (64, 16, 16), float16, "zero", float16, "neg", "col", float16, "neg", "col"),
    "nvvm.wmma_load": (X, Y, 8, 8, 4, "row", float64, "a", float64),
    "nvvm.wmma_mma": (regs("a", 4), [float64] * 4, struct(float64, 2), 8, 8, 4, "row", "col", float64, float64),
    "nvvm.wmma_store": (X, Y, [Z, W], [float64, float64], 8, 8, 4, "row", float64),
    "scf.condition": (X,),
    "scf.forall_in_parallel": (empty,),
    "scf.reduce": (),
    "scf.reduce_return": (X, int32),
    "scf.yield_": (),
    "vector.mask": (X, MASK, masked_body, [float32]),
    "vector.yield_": ([(Local("%red", float32), float32)],)
})

OPTIONS = {
    "nvvm.prmt": dict(hi=Z),
    "nvvm.mma_sp_sync": dict(ordered_metadata=True),
    "nvvm.mma_block_scale": dict(a_ptx_type="e2m1", b_ptx_type="e2m1"),
    "nvvm.mma_sp_block_scale": dict(a_ptx_type="e2m1", b_ptx_type="e2m1"),
}

# Each template encloses the actual builder output. $args contains the mutated
# function signature. A named operation lets the verifier ignore setup results.
MODULE_OPS = {
    "builtin.module", "func.func", "gpu.module", "gpu.binary", "llvm.func", "llvm.comdat",
    "llvm.linker_options", "llvm.mlir_global", "llvm.module_flags", "llvm.named_metadata", "memref.global_",
}
FUNCTION = "func.func @probe($args) {\n$op\nreturn\n}"
TARGET = "llvm.func @target() { llvm.return }\n"
BLOCK = "llvm.func @probe($args) {\n$op\n^out:\nllvm.return\n"
EH = ("llvm.func @personality() -> i32\n" + TARGET +
      "llvm.func @probe($args) attributes {personality = @personality} {\n")
INVOKE = "llvm.invoke @target() to ^out unwind ^handler : () -> ()"
HANDLER = "\n^out:\nllvm.return\n^handler:\n"
PAD = "%pad = llvm.landingpad cleanup : !llvm.struct<(ptr, i32)>"
LAUNCH = ("gpu.launch blocks(%i,%j,%k) in (%a=%n,%b=%n,%c=%n) "
          "threads(%l,%m,%o) in (%d=%n,%e=%n,%f=%n)")
GENERIC = ('linalg.generic {indexing_maps = [' + MAP + '], iterator_types = ["parallel"]} '
           'outs(%buf : memref<4xf32>) { ^bb0(%elem: f32):\n')
PARALLEL = "%n = arith.constant 1 : index\nscf.parallel (%i) = (%n) to (%n) step (%n) "
CONTEXT = {
    "gpu.func": ("gpu.module @g { $op }", "gpu.func"),
    "gpu.return_": ("gpu.module @g { gpu.func @k() kernel { $op } }", "gpu.return"),
    "gpu.launch_func": ("module attributes {gpu.container_module} {\ngpu.module @g { gpu.func @k() kernel { gpu.return } }\n" +
                        FUNCTION + "\n}", "gpu.launch_func"),
    "gpu.terminator": (FUNCTION.replace("$op", "%n = arith.constant 1 : index\n" + LAUNCH + " { $op }"), "gpu.terminator"),
    "gpu.yield_": (FUNCTION.replace("$op", "%n = arith.constant 0 : index\ngpu.warp_execute_on_lane_0(%n)[32] { $op }"), "gpu.yield"),
    "linalg.index": ("func.func @f(%buf: memref<4xf32>) { " + GENERIC + "$op\nlinalg.yield %elem : f32 } return }", "linalg.index"),
    "linalg.yield_": ("func.func @f(%buf: memref<4xf32>) { " + GENERIC + "$op } return }", "linalg.yield"),
    "llvm.blockaddress": ("llvm.func @target() { llvm.br ^bb\n^bb:\nllvm.blocktag <id = 1>\nllvm.return }\n" + FUNCTION,
                          "llvm.blockaddress"),
    "llvm.blocktag": ("llvm.func @target() { llvm.br ^bb\n^bb:\n$op\nllvm.return }", "llvm.blocktag"),
    "llvm.br": (BLOCK + "}", "llvm.br"),
    "llvm.cond_br": (BLOCK + "^other:\nllvm.return }", "llvm.cond_br"),
    "llvm.switch": (BLOCK + "^other:\nllvm.return }", "llvm.switch"),
    "llvm.indirectbr": (BLOCK + "}", "llvm.indirectbr"),
    "llvm.return_": ("llvm.func @f() { $op }", "llvm.return"),
    "llvm.unreachable": ("llvm.func @f() { $op }", "llvm.unreachable"),
    "llvm.comdat_selector": ("llvm.comdat @c { $op }", "llvm.comdat_selector"),
    "llvm.mlir_addressof": (TARGET + FUNCTION, "llvm.mlir.addressof"),
    "llvm.dso_local_equivalent": (TARGET + FUNCTION, "llvm.dso_local_equivalent"),
    "llvm.mlir_alias": ("llvm.mlir.global @g() : i32\n$op", "llvm.mlir.alias"),
    "llvm.mlir_ifunc": ("llvm.func @resolve() -> !llvm.ptr { %p = llvm.mlir.zero : !llvm.ptr llvm.return %p : !llvm.ptr }\n$op", "llvm.mlir.ifunc"),
    "llvm.mlir_global_ctors": (TARGET + "$op", "llvm.mlir.global_ctors"),
    "llvm.mlir_global_dtors": (TARGET + "$op", "llvm.mlir.global_dtors"),
    "llvm.invoke": (EH + "$op" + HANDLER + PAD + "\nllvm.return }", "llvm.invoke"),
    "llvm.landingpad": (EH + INVOKE + HANDLER + "$op\nllvm.return }", "llvm.landingpad"),
    "llvm.resume": (EH + INVOKE + HANDLER + PAD + "\n$op }", "llvm.resume"),
    "memref.get_global": ("memref.global @g : memref<4xf32>\n" + FUNCTION, "memref.get_global"),
    "memref.alloca_scope_return": (FUNCTION.replace("$op", "memref.alloca_scope { $op }"), "memref.alloca_scope.return"),
    "memref.atomic_yield": (FUNCTION.replace("$op", "%b = memref.alloca() : memref<f32>\n"
        "%r = memref.generic_atomic_rmw %b[] : memref<f32> { ^bb0(%old: f32): $op }"), "memref.atomic_yield"),
    "scf.condition": (FUNCTION.replace("$op", "scf.while : () -> () { $op } do { scf.yield }"), "scf.condition"),
    "scf.forall_in_parallel": (FUNCTION.replace("$op", "scf.forall (%i) in (4) { $op }"), "scf.forall.in_parallel"),
    "scf.reduce": (FUNCTION.replace("$op", PARALLEL + "{ $op }"), "scf.reduce"),
    "scf.reduce_return": (FUNCTION.replace("$op", "%v = arith.constant 0 : i32\n" + PARALLEL +
        "init (%v) -> i32 { scf.reduce(%v : i32) { ^bb0(%a: i32, %b: i32): $op } }"), "scf.reduce.return"),
    "scf.yield_": (FUNCTION.replace("$op", "scf.execute_region { $op }"), "scf.yield"),
    "vector.mask": (FUNCTION.replace("$op", "%data = arith.constant dense<1.0> : vector<4xf32>\n$op"), "vector.mask"),
    "vector.yield_": (FUNCTION.replace("$op", """
        %m = arith.constant dense<true> : vector<4xi1>
        %data = arith.constant dense<1.0> : vector<4xf32>
        %result = "vector.mask"(%m) ({
            %red = vector.reduction <add>, %data : vector<4xf32> into f32
            $op
        }) : (vector<4xi1>) -> f32"""), "vector.yield"),
}
