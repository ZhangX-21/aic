"""Builders for the GPU dialect ops (third_party/llvm-project/mlir/include/mlir/Dialect/GPU/IR/GPUOps.td), one per op, printed in
the op's assemblyFormat (gpu.func, gpu.launch and gpu.warp_execute_on_lane_0 as GPUDialect.cpp prints them).

Operands are SSA names, and (ssa, type) pairs where the format prints each operand's own type. The ops that may run
asynchronously take async_ (True: the op also returns a !gpu.async.token, last among its results) and async_dependencies (the
tokens it waits for). Enum operands are their keywords: dimension "x", shuffle mode "xor", reduction "add", transpose mode
"TRANSPOSE", ...

gpu.module, gpu.func, gpu.launch, gpu.all_reduce and gpu.warp_execute_on_lane_0 carry a region: body(region_builder, *block
arguments) emits its ops and returns what the terminator takes, and the builder writes the terminator.
"""

import collections
import sys
from enum import StrEnum, auto

from ..dtypes import float32, index, int1, int32
from ..ir import asm
from ..ir.asm import string
from ..ir.builder import (
    BoundDialect, Value, check_operands, nested_region, operand_list, region_operands, typed_results,
    unpack_operands,
)

CONTAINER_MODULE = "gpu.container_module"
MODULE = "gpu.module"
FUNC = "gpu.func"
BINARY = "gpu.binary"
ASYNC_TOKEN = "!gpu.async.token"
SPARSE_MATRIX = "!gpu.sparse.spmat_handle"
DENSE_TENSOR = "!gpu.sparse.dntensor_handle"
SPGEMM_DESCRIPTOR = "!gpu.sparse.spgemmop_handle"


class Dimension(StrEnum):
    X = auto()
    Y = auto()
    Z = auto()


class ShuffleMode(StrEnum):
    XOR = auto()
    DOWN = auto()
    UP = auto()
    IDX = auto()


def on(builder):
    """This dialect bound to `builder`: gpu.on(builder).thread_id("x") is gpu.thread_id(builder, "x")."""
    return BoundDialect(sys.modules[__name__], builder)


def _attr_dict(attrs, keyword=False):
    if not attrs:
        return ""
    entries = ", ".join(f"{k} = {v}" if v is not None else k for k, v in attrs.items())
    return f" attributes {{{entries}}}" if keyword else f" {{{entries}}}"


def _async(builder, name, rest, async_, async_dependencies, result_types=()):
    """Async operations append a token after their ordinary results."""
    async_dependencies = tuple(async_dependencies)
    head = "async" if async_ else ""
    if async_dependencies:
        head += (" " if head else "") + asm.index_list(async_dependencies)
    text = " ".join(x for x in (f"gpu.{name}", head, rest) if x)
    types = (*result_types, ASYNC_TOKEN) if async_ else result_types
    return typed_results(builder.create(text, results=len(types)), types)


def _as_tuple(values):
    return () if values is None else tuple(values) if isinstance(values, (tuple, list)) else (values,)


def _region_lines(arguments, argument_types, lines):
    """The lines of a region whose entry block prints its arguments."""
    if arguments:
        lines.insert(0, asm.block_header(arguments, argument_types))
    return lines


# --- ids and dimensions --------------------------------------------------------------------------------------------

def _dimension_op(builder, name, dimension, upper_bound):
    dimension = Dimension(dimension)
    bound = f" upper_bound {upper_bound}" if upper_bound is not None else ""
    return Value(builder.create(f"gpu.{name} {dimension}{bound}"), index)


def thread_id(builder, dimension, upper_bound=None):
    """gpu.thread_id: the index of the thread in its block along `dimension` (x / y / z)."""
    return _dimension_op(builder, "thread_id", dimension, upper_bound)


def block_id(builder, dimension, upper_bound=None):
    return _dimension_op(builder, "block_id", dimension, upper_bound)


def block_dim(builder, dimension, upper_bound=None):
    return _dimension_op(builder, "block_dim", dimension, upper_bound)


def grid_dim(builder, dimension, upper_bound=None):
    return _dimension_op(builder, "grid_dim", dimension, upper_bound)


def global_id(builder, dimension, upper_bound=None):
    return _dimension_op(builder, "global_id", dimension, upper_bound)


def cluster_id(builder, dimension, upper_bound=None):
    return _dimension_op(builder, "cluster_id", dimension, upper_bound)


def cluster_dim(builder, dimension, upper_bound=None):
    return _dimension_op(builder, "cluster_dim", dimension, upper_bound)


def cluster_block_id(builder, dimension, upper_bound=None):
    return _dimension_op(builder, "cluster_block_id", dimension, upper_bound)


def cluster_dim_blocks(builder, dimension, upper_bound=None):
    return _dimension_op(builder, "cluster_dim_blocks", dimension, upper_bound)


def lane_id(builder, upper_bound=None):
    bound = f" upper_bound {upper_bound}" if upper_bound is not None else ""
    return Value(builder.create(f"gpu.lane_id{bound}"), index)


def _subgroup_index(builder, name, upper_bound, result_type):
    bound = f" upper_bound {upper_bound}" if upper_bound is not None else ""
    return Value(builder.create(f"gpu.{name}{bound} : {result_type}"), result_type)


def subgroup_id(builder, upper_bound=None, result_type=index):
    return _subgroup_index(builder, "subgroup_id", upper_bound, result_type)


def subgroup_size(builder, upper_bound=None, result_type=index):
    return _subgroup_index(builder, "subgroup_size", upper_bound, result_type)


def num_subgroups(builder, upper_bound=None, result_type=index):
    return _subgroup_index(builder, "num_subgroups", upper_bound, result_type)


# --- synchronization and warp-level ops ----------------------------------------------------------------------------

def barrier(builder, memfence=None, named_barrier=None, scope=None):
    """gpu.barrier; memfence: the address spaces it fences ("workgroup", "global", ...; [] for none), named_barrier: an
    (ssa, type) pair from initialize_named_barrier, scope: "subgroup" / "workgroup" / "cluster"."""
    if named_barrier:
        unpack_operands("gpu.barrier", (named_barrier,))
    named = f" named({named_barrier[0]} : {named_barrier[1]})" if named_barrier else ""
    fence = "" if memfence is None else f" memfence [{', '.join(f'#gpu.address_space<{s}>' for s in memfence)}]"
    scoped = f" scope <{scope}>" if scope else ""
    return builder.create(f"gpu.barrier{named}{fence}{scoped}", results=0)


def initialize_named_barrier(builder, member_count, member_type=int32, result_type="!gpu.named_barrier"):
    name = builder.create(f"gpu.initialize_named_barrier {member_count} : {member_type} -> {result_type}")
    return Value(name, result_type)


def shuffle(builder, mode, value, offset, width, ty=float32):
    """gpu.shuffle: (the value of lane `offset` by `mode` (xor / down / up / idx) among `width` lanes, whether it was valid);
    offset and width are i32 SSA values."""
    name = builder.create(f"gpu.shuffle {mode} {value}, {offset}, {width} : {ty}", results=2)
    return typed_results(name, [ty, int1])


def rotate(builder, value, offset, width, ty=float32):
    """gpu.rotate: (the value of lane (id + offset) mod width, whether it was valid); offset and width are constants."""
    name = builder.create(f"gpu.rotate {value}, {offset}, {width} : {ty}", results=2)
    return typed_results(name, [ty, int1])


def ballot(builder, predicate, result_type=int32):
    name = builder.create(f"gpu.ballot {predicate} : {result_type}")
    return Value(name, result_type)


def subgroup_broadcast(builder, source, broadcast_type, ty, lane=None):
    """gpu.subgroup_broadcast: source of the first active lane (broadcast_type "first_active_lane") or of lane `lane`
    ("specific_lane")."""
    if (broadcast_type == "specific_lane") != (lane is not None):
        raise ValueError("gpu.subgroup_broadcast requires lane exactly for specific_lane")
    shown = f" {lane}" if lane else ""
    name = builder.create(f"gpu.subgroup_broadcast {source}, {broadcast_type}{shown} : {ty}")
    return Value(name, ty)


def subgroup_reduce(builder, op, value, ty=float32, uniform=False, cluster_size=None, cluster_stride=None, result_type=None):
    """gpu.subgroup_reduce: `op` (add / mul / minnumf / maxsi / and / ...) over the subgroup, or over clusters of cluster_size
    lanes cluster_stride apart."""
    if cluster_size is None and cluster_stride not in (None, 1):
        raise ValueError("gpu.subgroup_reduce non-default stride requires cluster_size")
    flag = " uniform" if uniform else ""
    cluster = ""
    if cluster_size is not None:
        stride = f", stride = {cluster_stride}" if cluster_stride is not None else ""
        cluster = f" cluster(size = {cluster_size}{stride})"
    name = builder.create(f"gpu.subgroup_reduce {op} {value}{flag}{cluster} : {asm.functional_type([ty], [result_type or ty])}")
    return Value(name, result_type or ty)


def all_reduce(builder, value, ty=float32, op=None, body=None, uniform=False):
    """gpu.all_reduce over the workgroup: by the enum `op` (add / ...), or by body(region_builder, lhs, rhs) returning the
    combined value (the builder writes gpu.yield)."""
    if (op is None) == (body is None):
        raise ValueError("gpu.all_reduce requires exactly one of op or body")
    head = f" {op}" if op else ""
    flag = " uniform" if uniform else ""
    lines = []
    if body is not None:
        def combine(region, lhs, rhs):
            values = _as_tuple(body(region, lhs, rhs))
            yield_(region, region_operands("gpu.yield", values, [ty]))

        arguments, inner, _ = nested_region(builder, combine, argument_types=[ty, ty])
        lines = _region_lines(arguments, [ty, ty], inner)
    name = builder.create(f"gpu.all_reduce{head} {value}{flag}", region=lines, trailer=f" : {asm.functional_type([ty], [ty])}")
    return Value(name, ty)


def yield_(builder, values=()):
    """gpu.yield; values: (ssa, type) pairs."""
    operands = operand_list("gpu.yield", values)
    return builder.create(f"gpu.yield {operands}" if operands else "gpu.yield", results=0)


def terminator(builder):
    return builder.create("gpu.terminator", results=0)


def return_(builder, values=()):
    """gpu.return; values: (ssa, type) pairs."""
    operands = operand_list("gpu.return", values)
    return builder.create(f"gpu.return {operands}" if operands else "gpu.return", results=0)


def warp_execute_on_lane_0(builder, lane_id, warp_size, body, args=(), result_types=(), block_argument_types=None,
                           yielded_types=None):
    """gpu.warp_execute_on_lane_0: body(region_builder, *block_arguments) runs on lane 0 only and returns the values to yield.
    args: (ssa, type) pairs passed in; block_argument_types / yielded_types: the types inside the region (the whole warp's) of
    the arguments / the yielded values, by default those of args / result_types (each lane's share)."""
    args = tuple(args)
    _, arg_types = unpack_operands("gpu.warp_execute_on_lane_0", args)
    types = arg_types if block_argument_types is None else block_argument_types
    yielded_types = result_types if yielded_types is None else yielded_types
    if len(types) != len(args) or len(yielded_types) != len(result_types):
        raise ValueError("gpu.warp_execute_on_lane_0 region signature arity mismatch")

    def region_body(region, *arguments):
        values = _as_tuple(body(region, *arguments))
        operands = region_operands("gpu.yield", values, yielded_types)
        if operands:
            yield_(region, operands)
    arguments, inner, _ = nested_region(builder, region_body, argument_types=types)
    shown = f" args({', '.join(v for v, _ in args)} : {', '.join(t for _, t in args)})" if args else ""
    results = f" -> ({', '.join(result_types)})" if result_types else ""
    names = builder.create(f"gpu.warp_execute_on_lane_0({lane_id})[{warp_size}]{shown}{results}", results=len(result_types),
                          region=_region_lines(arguments, types, inner))
    return typed_results(names, result_types)


def printf(builder, format, args=()):
    """gpu.printf; format: the format string, args: (ssa, type) pairs."""
    operands = operand_list("gpu.printf", args)
    shown = f", {operands}" if operands else ""
    return builder.create(f"gpu.printf {string(format)}{shown}", results=0)


# --- memory --------------------------------------------------------------------------------------------------------

def dynamic_shared_memory(builder, result_type="memref<?xi8, #gpu.address_space<workgroup>>"):
    """gpu.dynamic_shared_memory: the dynamic shared memory of the block, as a 1-D i8 memref in workgroup memory."""
    name = builder.create(f"gpu.dynamic_shared_memory : {result_type}")
    return Value(name, result_type)


def alloc(builder, memref_type, dynamic_sizes=(), symbols=(), host_shared=False, async_=False, async_dependencies=()):
    dynamic_sizes, symbols = tuple(dynamic_sizes), tuple(symbols)
    asm.check_allocation("gpu.alloc", memref_type, dynamic_sizes, symbols)
    flag = "host_shared " if host_shared else ""
    shown_symbols = f"[{', '.join(symbols)}]" if symbols else ""
    return _async(builder, "alloc", f"{flag}({', '.join(dynamic_sizes)}){shown_symbols} : {memref_type}", async_,
                  async_dependencies, result_types=(memref_type,))


def dealloc(builder, memref, async_=False, async_dependencies=()):
    """memref: an (ssa, type) pair."""
    unpack_operands("gpu.dealloc", (memref,))
    return _async(builder, "dealloc", f"{memref[0]} : {memref[1]}", async_, async_dependencies)


def memcpy(builder, dst, src, async_=False, async_dependencies=()):
    """dst, src: (ssa, type) pairs."""
    unpack_operands("gpu.memcpy", (dst, src,))
    return _async(builder, "memcpy", f"{dst[0]}, {src[0]} : {dst[1]}, {src[1]}", async_, async_dependencies)


def memset(builder, dst, value, async_=False, async_dependencies=()):
    """dst, value: (ssa, type) pairs."""
    unpack_operands("gpu.memset", (dst, value,))
    return _async(builder, "memset", f"{dst[0]}, {value[0]} : {dst[1]}, {value[1]}", async_, async_dependencies)


def host_register(builder, value, ty):
    return builder.create(f"gpu.host_register {value} : {ty}", results=0)


def host_unregister(builder, value, ty):
    return builder.create(f"gpu.host_unregister {value} : {ty}", results=0)


def wait(builder, async_dependencies=(), async_=False):
    """gpu.wait: block on the tokens (async_: return a token that is ready when they are instead)."""
    return _async(builder, "wait", "", async_, async_dependencies)


def set_default_device(builder, device_index):
    return builder.create(f"gpu.set_default_device {device_index}", results=0)


# --- MMA matrices --------------------------------------------------------------------------------------------------

def subgroup_mma_load_matrix(builder, source, indices, lead_dimension, result_type, transpose=False):
    """gpu.subgroup_mma_load_matrix; source: (memref ssa, type), result_type: !gpu.mma_matrix<16x16xf16, "AOp">."""
    asm.check_access("gpu.subgroup_mma_load_matrix", source, indices)
    flag = " transpose" if transpose else ""
    name = builder.create(f"gpu.subgroup_mma_load_matrix {source[0]}{asm.index_list(indices)} leadDimension {lead_dimension}"
                          f"{flag} : {source[1]} -> {result_type}")
    return Value(name, result_type)


def subgroup_mma_store_matrix(builder, source, destination, indices, lead_dimension, transpose=False):
    """source: (matrix ssa, type), destination: (memref ssa, type)."""
    unpack_operands("gpu.subgroup_mma_store_matrix", (source,))
    asm.check_access("gpu.subgroup_mma_store_matrix", destination, indices)
    flag = " transpose" if transpose else ""
    return builder.create(f"gpu.subgroup_mma_store_matrix {source[0]}, {destination[0]}{asm.index_list(indices)} leadDimension "
                          f"{lead_dimension}{flag} : {source[1]}, {destination[1]}", results=0)


def subgroup_mma_compute(builder, a, b, c, a_type, b_type, c_type, a_transpose=False, b_transpose=False):
    """gpu.subgroup_mma_compute: a * b + c of mma matrices; the result has c's type."""
    flags = (" a_transpose" if a_transpose else "") + (" b_transpose" if b_transpose else "")
    name = builder.create(f"gpu.subgroup_mma_compute {a}, {b}, {c}{flags} : {a_type}, {b_type} -> {c_type}")
    return Value(name, c_type)


def subgroup_mma_constant_matrix(builder, value, result_type):
    name = builder.create(f"gpu.subgroup_mma_constant_matrix {value} : {result_type}")
    return Value(name, result_type)


def subgroup_mma_elementwise(builder, op_type, args, arg_types, result_type):
    """gpu.subgroup_mma_elementwise: op_type (addf / mulf / maxf / negatef / extf / ...) applied to mma matrices."""
    check_operands("gpu.subgroup_mma_elementwise", args, arg_types)
    name = builder.create(f"gpu.subgroup_mma_elementwise {op_type} {', '.join(args)} : {asm.functional_type(arg_types, [result_type])}")
    return Value(name, result_type)


def subgroup_mma_extract_thread_local(builder, matrix, indices, matrix_type, result_type):
    name = builder.create(f"gpu.subgroup_mma_extract_thread_local {matrix}{asm.index_list(indices)} : {matrix_type} -> {result_type}")
    return Value(name, result_type)


def subgroup_mma_insert_thread_local(builder, value, matrix, indices, value_type, matrix_type):
    name = builder.create(f"gpu.subgroup_mma_insert_thread_local {value}, {matrix}{asm.index_list(indices)} : {value_type}, "
                          f"{matrix_type} -> {matrix_type}")
    return Value(name, matrix_type)


# --- kernels, modules, launches ------------------------------------------------------------------------------------

def _attributions(keyword, arguments, types, attrs=None):
    if not arguments and not attrs:
        return ""
    if attrs is None:
        attrs = [None] * len(arguments)
    fields = [f"{arg} : {ty}" + (f" {attr}" if attr else "")
              for arg, ty, attr in zip(arguments, types, attrs, strict=True)]
    return f" {keyword}({', '.join(fields)})"


def func(builder, sym_name, argument_types, body, result_types=(), kernel=False, workgroup=(), private=(), attrs=None,
         argument_attrs=None, workgroup_attrs=None, argument_names=None):
    """gpu.func @sym_name. body(region_builder, *arguments, *workgroup buffers, *private buffers) returns the values gpu.return
    takes (None for none); workgroup / private: the memref types of the attributions; attrs: the `attributes {...}` entries
    {name: attribute text}; argument_attrs: per argument, the attribute dict text after its type ({llvm.noalias}) or None."""
    if argument_attrs is None:
        argument_attrs = [None] * len(argument_types)
    if len(argument_attrs) != len(argument_types):
        raise ValueError("gpu.func requires one attribute entry per argument")
    if workgroup_attrs is not None and len(workgroup_attrs) != len(workgroup):
        raise ValueError("gpu.func requires one attribute entry per workgroup buffer")

    def emit(region, *args):
        return_(region, region_operands("gpu.return", _as_tuple(body(region, *args)), result_types))

    types = [*argument_types, *workgroup, *private]
    arguments, inner, _ = nested_region(builder, emit, argument_types=types, argument_names=argument_names)
    params = arguments[:len(argument_types)]
    workgroup_buffers = arguments[len(argument_types):len(argument_types) + len(workgroup)]
    private_buffers = arguments[len(argument_types) + len(workgroup):]
    signature = ", ".join(f"{a}: {t}" + (f" {d}" if d else "")
                          for a, t, d in zip(params, argument_types, argument_attrs, strict=True))
    results = "" if not result_types else f" -> {result_types[0]}" if len(result_types) == 1 else f" -> ({', '.join(result_types)})"
    head = (f"gpu.func @{sym_name}({signature}){results}{_attributions('workgroup', workgroup_buffers, workgroup, workgroup_attrs)}"
            f"{_attributions('private', private_buffers, private)}{' kernel' if kernel else ''}{_attr_dict(attrs, keyword=True)}")
    return builder.create(head, results=0, region=inner)


def module(builder, sym_name, body, targets=None, offloading_handler=None, attrs=None, visibility=None, dlti=None):
    """gpu.module @sym_name; body(region_builder) emits the gpu.func / llvm ops in it; targets: attribute texts
    ([#nvvm.target<chip = "sm_100a">]); attrs: the `attributes {...}` entries."""
    _, inner, returned = nested_region(builder, body)
    check_operands("gpu.module", returned, ())
    parts = ["gpu.module", f"{visibility}" if visibility else "", f"@{sym_name}",
             f"<{offloading_handler}>" if offloading_handler else "", f"[{', '.join(targets)}]" if targets else "",
             f"dlti = {dlti}" if dlti else ""]
    return builder.create(" ".join(p for p in parts if p) + _attr_dict(attrs, keyword=True), results=0, region=inner)


def binary(builder, sym_name, objects, offloading_handler=None, visibility=None):
    """gpu.binary @sym_name: the compiled `objects` (#gpu.object<...> attribute texts)."""
    parts = ["gpu.binary", visibility or "", f"@{sym_name}", f"<{offloading_handler}>" if offloading_handler else "",
             f"[{', '.join(objects)}]"]
    return builder.create(" ".join(p for p in parts if p), results=0)


def _check_launch_dimensions(grid, block, cluster):
    for name, sizes in (("grid", grid), ("block", block), ("cluster", cluster)):
        if name == "cluster" and sizes is None:
            continue
        if isinstance(sizes, str) or len(sizes) != 3:
            raise ValueError(f"GPU launch requires three {name} dimensions")


def launch_func(builder, kernel, grid, block, args=(), cluster=None, dynamic_shared_memory_size=None, dimension_type=None,
                cooperative=False, async_object=None, async_=False, async_dependencies=()):
    """gpu.launch_func of `kernel` ("@module::@func"): grid / block / cluster are 3 SSA sizes, args (ssa, type) pairs;
    dimension_type: the sizes' type when not index; async_object: an (ssa, type) pair of the stream."""
    if async_object:
        unpack_operands("gpu.launch_func", (async_object,))
    _check_launch_dimensions(grid, block, cluster)
    args = tuple(args)
    unpack_operands("gpu.launch_func", args)
    parts = [f"<{async_object[0]} : {async_object[1]}>" if async_object else "", kernel,
             f"clusters in ({', '.join(cluster)})" if cluster else "", f"blocks in ({', '.join(grid)})",
             f"threads in ({', '.join(block)})", f": {dimension_type}" if dimension_type else "",
             f"dynamic_shared_memory_size {dynamic_shared_memory_size}" if dynamic_shared_memory_size else "",
             "cooperative" if cooperative else "",
             f"args({', '.join(f'{v} : {t}' for v, t in args)})" if args else ""]
    return _async(builder, "launch_func", " ".join(p for p in parts if p), async_, async_dependencies)


LaunchArguments = collections.namedtuple(
    "LaunchArguments", "block_ids thread_ids grid_size block_size cluster_ids cluster_size workgroup private")


def launch(builder, grid, block, body, cluster=None, dynamic_shared_memory_size=None, workgroup=(), private=(),
           kernel_module=None, kernel_function=None, cooperative=False, async_object=None, async_=False, async_dependencies=()):
    """gpu.launch of an inline kernel: grid / block / cluster are 3 index SSA sizes; body(region_builder, LaunchArguments)
    emits the kernel (the builder writes gpu.terminator); workgroup / private: memref types of the attributions."""
    if async_object:
        unpack_operands("gpu.launch", (async_object,))
    async_dependencies = tuple(async_dependencies)
    if async_dependencies and not async_:
        raise ValueError("gpu.launch requires async_=True when dependencies are supplied")
    _check_launch_dimensions(grid, block, cluster)
    cluster_count = 6 if cluster else 0
    split = {}

    def region_body(region, *arguments):
        it = iter(arguments)
        take = lambda n: tuple(next(it) for _ in range(n))
        split["args"] = LaunchArguments(take(3), take(3), take(3), take(3), take(3) if cluster else (), take(3) if cluster else (),
                                        take(len(workgroup)), take(len(private)))
        returned = body(region, split["args"])
        check_operands("gpu.launch", _as_tuple(returned), ())
        terminator(region)

    types = [index] * (12 + cluster_count) + list(workgroup) + list(private)
    _, inner, _ = nested_region(builder, region_body, argument_types=types)
    a = split["args"]

    def assignment(keyword, ids, sizes, operands):
        return (f" {keyword}({', '.join(ids)}) in ("
                f"{', '.join(f'{s} = {o}' for s, o in zip(sizes, operands, strict=True))})")
    head = "gpu.launch"
    if async_object:
        head += f" <{async_object[0]} : {async_object[1]}>"
    if async_:
        head += " async" + (f" {asm.index_list(async_dependencies)}" if async_dependencies else "")
    if cluster:
        head += assignment("clusters", a.cluster_ids, a.cluster_size, cluster)
    head += assignment("blocks", a.block_ids, a.grid_size, grid) + assignment("threads", a.thread_ids, a.block_size, block)
    if dynamic_shared_memory_size:
        head += f" dynamic_shared_memory_size {dynamic_shared_memory_size}"
    if kernel_module:
        head += f" module(@{kernel_module})"
    if kernel_function:
        head += f" function(@{kernel_function})"
    if cooperative:
        head += " cooperative"
    head += _attributions("workgroup", a.workgroup, workgroup) + _attributions("private", a.private, private)
    names = builder.create(head, results=1 if async_ else 0, region=inner)
    return typed_results(names, (ASYNC_TOKEN,) if async_ else ())


# --- sparse linear algebra (cuSPARSE handles) ----------------------------------------------------------------------

def _mode(mode):
    return f"{{{mode}}}" if mode else ""


def create_dn_tensor(builder, memref, dims, async_=False, async_dependencies=()):
    """gpu.create_dn_tensor: a dense tensor handle over memref ((ssa, type)) of the index sizes `dims`."""
    unpack_operands("gpu.create_dn_tensor", (memref,))
    dims = tuple(dims)
    return _async(builder, "create_dn_tensor", f"{memref[0]}, {', '.join(dims)} : {', '.join([index] * len(dims))} into "
                                               f"{memref[1]}", async_, async_dependencies, result_types=(DENSE_TENSOR,))


def destroy_dn_tensor(builder, dense_tensor, async_=False, async_dependencies=()):
    return _async(builder, "destroy_dn_tensor", dense_tensor, async_, async_dependencies)


def create_coo(builder, rows, cols, nnz, row_indices, col_indices, values, async_=False, async_dependencies=()):
    """row_indices, col_indices, values: (memref ssa, type) pairs."""
    unpack_operands("gpu.create_coo", (row_indices, col_indices, values,))
    return _async(builder, "create_coo", f"{rows}, {cols}, {nnz}, {row_indices[0]}, {col_indices[0]}, {values[0]} : "
                                         f"{row_indices[1]}, {col_indices[1]}, {values[1]}", async_, async_dependencies, result_types=(SPARSE_MATRIX,))


def create_coo_aos(builder, rows, cols, nnz, indices, values, async_=False, async_dependencies=()):
    unpack_operands("gpu.create_coo_aos", (indices, values,))
    return _async(builder, "create_coo_aos", f"{rows}, {cols}, {nnz}, {indices[0]}, {values[0]} : {indices[1]}, {values[1]}",
                  async_, async_dependencies, result_types=(SPARSE_MATRIX,))


def create_csr(builder, rows, cols, nnz, row_positions, col_indices, values, async_=False, async_dependencies=()):
    unpack_operands("gpu.create_csr", (row_positions, col_indices, values,))
    return _async(builder, "create_csr", f"{rows}, {cols}, {nnz}, {row_positions[0]}, {col_indices[0]}, {values[0]} : "
                                         f"{row_positions[1]}, {col_indices[1]}, {values[1]}", async_, async_dependencies, result_types=(SPARSE_MATRIX,))


def create_csc(builder, rows, cols, nnz, col_positions, row_indices, values, async_=False, async_dependencies=()):
    unpack_operands("gpu.create_csc", (col_positions, row_indices, values,))
    return _async(builder, "create_csc", f"{rows}, {cols}, {nnz}, {col_positions[0]}, {row_indices[0]}, {values[0]} : "
                                         f"{col_positions[1]}, {row_indices[1]}, {values[1]}", async_, async_dependencies, result_types=(SPARSE_MATRIX,))


def create_bsr(builder, block_rows, block_cols, block_nnz, row_block_size, col_block_size, block_row_positions,
               block_col_indices, values, async_=False, async_dependencies=()):
    unpack_operands("gpu.create_bsr", (block_row_positions, block_col_indices, values,))
    return _async(builder, "create_bsr", f"{block_rows}, {block_cols}, {block_nnz}, {row_block_size}, {col_block_size}, "
                                         f"{block_row_positions[0]}, {block_col_indices[0]}, {values[0]} : "
                                         f"{block_row_positions[1]}, {block_col_indices[1]}, {values[1]}",
                  async_, async_dependencies, result_types=(SPARSE_MATRIX,))


def create_2to4_spmat(builder, rows, cols, memref, prune_flag="PRUNE_AND_CHECK", async_=False, async_dependencies=()):
    """gpu.create_2to4_spmat: a 2:4 structured sparse matrix of memref ((ssa, type)); prune_flag: NONE / PRUNE_ONLY / ..."""
    unpack_operands("gpu.create_2to4_spmat", (memref,))
    return _async(builder, "create_2to4_spmat", f"{{{prune_flag}}} {rows}, {cols}, {memref[0]} : {memref[1]}", async_,
                  async_dependencies, result_types=(SPARSE_MATRIX,))


def destroy_sp_mat(builder, sparse_matrix, async_=False, async_dependencies=()):
    return _async(builder, "destroy_sp_mat", sparse_matrix, async_, async_dependencies)


def spmat_get_size(builder, sparse_matrix, async_=False, async_dependencies=()):
    """gpu.spmat_get_size: (rows, cols, nnz) of the sparse matrix."""
    return _async(builder, "spmat_get_size", sparse_matrix, async_, async_dependencies, result_types=(index,) * 3)


def set_csr_pointers(builder, sparse_matrix, positions, coordinates, values, async_=False, async_dependencies=()):
    unpack_operands("gpu.set_csr_pointers", (positions, coordinates, values,))
    return _async(builder, "set_csr_pointers", f"{sparse_matrix}, {positions[0]}, {coordinates[0]}, {values[0]} : "
                                               f"{positions[1]}, {coordinates[1]}, {values[1]}", async_, async_dependencies)


def spmv_buffer_size(builder, spmat_a, dn_x, dn_y, compute_type, mode_a=None, async_=False, async_dependencies=()):
    return _async(builder, "spmv_buffer_size", f"{spmat_a}{_mode(mode_a)}, {dn_x}, {dn_y} into {compute_type}", async_,
                  async_dependencies, result_types=(index,))


def spmv(builder, spmat_a, dn_x, dn_y, buffer, compute_type, mode_a=None, async_=False, async_dependencies=()):
    """gpu.spmv: y = A x; buffer: the (memref ssa, type) workspace."""
    unpack_operands("gpu.spmv", (buffer,))
    return _async(builder, "spmv", f"{spmat_a}{_mode(mode_a)}, {dn_x}, {dn_y}, {buffer[0]} : {buffer[1]} into {compute_type}",
                  async_, async_dependencies)


def spmm_buffer_size(builder, spmat_a, dn_b, dn_c, compute_type, buffer_count=1, mode_a=None, mode_b=None, async_=False,
                     async_dependencies=()):
    if type(buffer_count) is not int or buffer_count < 1:
        raise ValueError("gpu.spmm_buffer_size requires a positive buffer count")
    types = ", ".join([index] * buffer_count)
    return _async(builder, "spmm_buffer_size", f"{spmat_a}{_mode(mode_a)}, {dn_b}{_mode(mode_b)}, {dn_c} : {types} into "
                                               f"{compute_type}", async_, async_dependencies, result_types=(index,) * buffer_count)


def spmm(builder, spmat_a, dn_b, dn_c, buffers, compute_type, mode_a=None, mode_b=None, async_=False, async_dependencies=()):
    """gpu.spmm: C = A B; buffers: (memref ssa, type) workspaces."""
    buffers = tuple(buffers)
    unpack_operands("gpu.spmm", buffers)
    return _async(builder, "spmm", f"{spmat_a}{_mode(mode_a)}, {dn_b}{_mode(mode_b)}, {dn_c}, {', '.join(v for v, _ in buffers)} : "
                                   f"{', '.join(t for _, t in buffers)} into {compute_type}", async_, async_dependencies)


def sddmm_buffer_size(builder, dn_a, dn_b, spmat_c, compute_type, mode_a=None, mode_b=None, async_=False, async_dependencies=()):
    return _async(builder, "sddmm_buffer_size", f"{dn_a}{_mode(mode_a)}, {dn_b}{_mode(mode_b)}, {spmat_c} into {compute_type}",
                  async_, async_dependencies, result_types=(index,))


def sddmm(builder, dn_a, dn_b, spmat_c, buffer, compute_type, mode_a=None, mode_b=None, async_=False, async_dependencies=()):
    """gpu.sddmm: C = (A B) masked by the sparsity of C."""
    unpack_operands("gpu.sddmm", (buffer,))
    return _async(builder, "sddmm", f"{dn_a}{_mode(mode_a)}, {dn_b}{_mode(mode_b)}, {spmat_c}, {buffer[0]} : {buffer[1]} into "
                                    f"{compute_type}", async_, async_dependencies)


def spgemm_create_descr(builder, async_=False, async_dependencies=()):
    return _async(builder, "spgemm_create_descr", "", async_, async_dependencies, result_types=(SPGEMM_DESCRIPTOR,))


def spgemm_destroy_descr(builder, descriptor, async_=False, async_dependencies=()):
    return _async(builder, "spgemm_destroy_descr", descriptor, async_, async_dependencies)


def spgemm_work_estimation_or_compute(builder, kind, spmat_a, spmat_b, spmat_c, descriptor, buffer_size, buffer, compute_type,
                                      mode_a=None, mode_b=None, async_=False, async_dependencies=()):
    """kind: WORK_ESTIMATION / COMPUTE; buffer: (memref ssa, type). Returns the new buffer size (and the token)."""
    unpack_operands("gpu.spgemm_work_estimation_or_compute", (buffer,))
    return _async(builder, "spgemm_work_estimation_or_compute",
                  f"{{{kind}}} {spmat_a}{_mode(mode_a)}, {spmat_b}{_mode(mode_b)}, {spmat_c}, {descriptor}, {buffer_size}, "
                  f"{buffer[0]} : {compute_type} into {buffer[1]}", async_, async_dependencies, result_types=(index,))


def spgemm_copy(builder, spmat_a, spmat_b, spmat_c, descriptor, compute_type, mode_a=None, mode_b=None, async_=False,
                async_dependencies=()):
    return _async(builder, "spgemm_copy", f"{spmat_a}{_mode(mode_a)}, {spmat_b}{_mode(mode_b)}, {spmat_c}, {descriptor} : "
                                          f"{compute_type}", async_, async_dependencies)
