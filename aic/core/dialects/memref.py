"""Builders for the memref dialect ops (third_party/llvm-project/mlir/include/mlir/Dialect/MemRef/IR/MemRefOps.td), one per op,
printed in the op's assemblyFormat (the five ops with a custom printer as MemRefOps.cpp prints them).

Memref operands are (ssa name, memref type) pairs, as tensor operands in tensor.py, since the formats print their types; index
and scalar operands are SSA names (a stored or atomically updated scalar is a pair too: its type is printed). Result types are
type texts. Offset / size / stride lists mix static ints and index SSA names: [0, %i, 4]. Optional attributes are keyword
arguments, left out of the text when None.

alloca_scope and generic_atomic_rmw carry a region: body(region_builder, *block_arguments) emits its ops and returns what the
terminator takes, as for linalg.generic; the builder writes the terminator.
"""

import sys

from .. import dtypes
from ..ir import asm
from ..ir.asm import element_type, functional_type, index_list
from ..ir.builder import (
    BoundDialect, Value, check_operands, nested_region, operand_list, typed_results, unpack_operands,
)


def on(builder):
    """This dialect bound to `builder`: memref.on(builder).load(m, [i]) is memref.load(builder, m, [i])."""
    return BoundDialect(sys.modules[__name__], builder)


def _alignment(alignment):
    asm.check_alignment("memref", alignment)
    return f" alignment = {alignment}" if alignment is not None else ""


def _names(values):
    return ", ".join(values)


# --- allocation ----------------------------------------------------------------------------------------------------

def alloc(builder, result_type, dynamic_sizes=(), symbol_operands=(), alignment=None):
    """memref.alloc: a new buffer of `result_type` (one index per dynamic dim; symbol operands of an affine layout)."""
    dynamic_sizes, symbol_operands = tuple(dynamic_sizes), tuple(symbol_operands)
    asm.check_allocation("memref.alloc", result_type, dynamic_sizes, symbol_operands)
    symbols = f"[{_names(symbol_operands)}]" if symbol_operands else ""
    name = builder.create(f"memref.alloc({_names(dynamic_sizes)}){symbols}{_alignment(alignment)} : {result_type}")
    return Value(name, result_type)


def alloca(builder, result_type, dynamic_sizes=(), symbol_operands=(), alignment=None):
    """memref.alloca: a buffer on the stack, freed when the enclosing AutomaticAllocationScope returns."""
    dynamic_sizes, symbol_operands = tuple(dynamic_sizes), tuple(symbol_operands)
    asm.check_allocation("memref.alloca", result_type, dynamic_sizes, symbol_operands)
    symbols = f"[{_names(symbol_operands)}]" if symbol_operands else ""
    name = builder.create(f"memref.alloca({_names(dynamic_sizes)}){symbols}{_alignment(alignment)} : {result_type}")
    return Value(name, result_type)


def alloca_scope(builder, body, result_types=()):
    """memref.alloca_scope: the allocas of `body` are freed at its end; body(region_builder) returns the values it returns."""
    _, lines, values = nested_region(builder, body)
    check_operands("memref.alloca_scope.return", values, result_types)
    if result_types:
        lines.append(f"  memref.alloca_scope.return {_names(values)} : {', '.join(result_types)}")
        names = builder.create(f"memref.alloca_scope -> ({', '.join(result_types)})", results=len(result_types), region=lines)
        return typed_results(names, result_types)
    return builder.create("memref.alloca_scope", results=0, region=lines)


def alloca_scope_return(builder, values=()):
    """memref.alloca_scope.return: the terminator of an alloca_scope region; `values` are (ssa, type) pairs."""
    operands = operand_list("memref.alloca_scope.return", values)
    return builder.create(f"memref.alloca_scope.return {operands}" if operands else "memref.alloca_scope.return", results=0)


def dealloc(builder, memref):
    """memref.dealloc: free a buffer made by alloc."""
    unpack_operands("memref.dealloc", (memref,))
    value, ty = memref
    return builder.create(f"memref.dealloc {value} : {ty}", results=0)


def realloc(builder, source, result_type, dynamic_result_size=None, alignment=None):
    """memref.realloc: a 1-D buffer grown or shrunk to `result_type`, keeping its contents."""
    unpack_operands("memref.realloc", (source,))
    sizes = () if dynamic_result_size is None else (dynamic_result_size,)
    asm.check_allocation("memref.realloc", result_type, sizes)
    value, ty = source
    size = f"({dynamic_result_size})" if dynamic_result_size is not None else ""
    name = builder.create(f"memref.realloc {value}{size}{_alignment(alignment)} : {ty} to {result_type}")
    return Value(name, result_type)


# --- globals -------------------------------------------------------------------------------------------------------

def global_(builder, sym_name, memref_type, initial_value=None, sym_visibility=None, constant=False, alignment=None):
    """memref.global: a module-level buffer @sym_name. initial_value: an attribute text (dense<...>), "uninitialized", or None
    for an external declaration. sym_visibility: "private" / "nested" / None (public)."""
    visibility = f'"{sym_visibility}" ' if sym_visibility else ""
    const = "constant " if constant else ""
    init = f" = {initial_value}" if initial_value is not None else ""
    return builder.create(f"memref.global {visibility}{const}@{sym_name} : {memref_type}{init}{_alignment(alignment)}", results=0)


def get_global(builder, name, result_type):
    """memref.get_global: the buffer of the memref.global @name."""
    name = builder.create(f"memref.get_global @{name} : {result_type}")
    return Value(name, result_type)


# --- element access ------------------------------------------------------------------------------------------------

def _access_options(alignment, nontemporal, invariant=None):
    options = []
    if alignment is not None:
        asm.check_alignment("memref access", alignment)
        options.append(f"alignment({alignment})")
    if nontemporal is not None:
        options.append(f"nontemporal({str(nontemporal).lower()})")
    if invariant is not None:
        options.append(f"invariant({str(invariant).lower()})")
    return "".join(" " + o for o in options)


def load(builder, memref, indices, alignment=None, nontemporal=None, invariant=None):
    """memref.load: the element at `indices` (index SSA values)."""
    asm.check_access("memref.load", memref, indices)
    value, ty = memref
    name = builder.create(f"memref.load {value}[{_names(indices)}]{_access_options(alignment, nontemporal, invariant)} : {ty}")
    return Value(name, element_type(ty))


def store(builder, value, memref, indices, alignment=None, nontemporal=None):
    """memref.store: write the scalar `value` (an SSA name) at `indices`."""
    asm.check_access("memref.store", memref, indices)
    target, ty = memref
    return builder.create(f"memref.store {value}, {target}[{_names(indices)}]{_access_options(alignment, nontemporal)} : {ty}",
                          results=0)


def atomic_rmw(builder, kind, value, memref, indices):
    """memref.atomic_rmw: memref[indices] = kind(memref[indices], value), returning the old element. kind: an AtomicRMWKind
    keyword (addf, addi, assign, maximumf, ...); value: (ssa, type)."""
    asm.check_access("memref.atomic_rmw", memref, indices)
    unpack_operands("memref.atomic_rmw", (value,))
    (v, vty), (m, mty) = value, memref
    name = builder.create(f"memref.atomic_rmw {kind} {v}, {m}[{_names(indices)}] : ({vty}, {mty}) -> {vty}")
    return Value(name, vty)


def generic_atomic_rmw(builder, memref, indices, body):
    """memref.generic_atomic_rmw: memref[indices] = body(region_builder, current_value), atomically; returns the old element."""
    asm.check_access("memref.generic_atomic_rmw", memref, indices)
    m, ty = memref
    elem = element_type(ty)
    (current,), lines, values = nested_region(builder, body, argument_types=[elem])
    check_operands("memref.atomic_yield", values, (elem,))
    new, = values
    lines.insert(0, f"^bb0({current}: {elem}):")
    lines.append(f"  memref.atomic_yield {new} : {elem}")
    name = builder.create(f"memref.generic_atomic_rmw {m}[{_names(indices)}] : {ty}", region=lines)
    return Value(name, elem)


def atomic_yield(builder, value):
    """memref.atomic_yield: the terminator of a generic_atomic_rmw region; value: (ssa, type)."""
    operand = operand_list("memref.atomic_yield", (value,))
    return builder.create(f"memref.atomic_yield {operand}", results=0)


def prefetch(builder, memref, indices, is_write=False, locality_hint=3, is_data_cache=True):
    """memref.prefetch: a cache hint for the element at `indices` (locality 0 = none ... 3 = keep in cache)."""
    asm.check_access("memref.prefetch", memref, indices)
    m, ty = memref
    rw = "write" if is_write else "read"
    cache = "data" if is_data_cache else "instr"
    return builder.create(f"memref.prefetch {m}[{_names(indices)}], {rw}, locality<{locality_hint}>, {cache} : {ty}", results=0)


# --- copies and DMA ------------------------------------------------------------------------------------------------

def copy(builder, source, target):
    """memref.copy: every element of `source` into `target` (same shape)."""
    unpack_operands("memref.copy", (source, target))
    (s, sty), (t, tty) = source, target
    return builder.create(f"memref.copy {s}, {t} : {sty} to {tty}", results=0)


def dma_start(builder, source, source_indices, target, target_indices, num_elements, tag, tag_indices, stride=None,
              elements_per_stride=None):
    """memref.dma_start: start copying `num_elements` from source[source_indices] to target[target_indices], completion
    signalled on tag[tag_indices]; `stride` / `elements_per_stride` for a strided transfer."""
    asm.check_access("memref.dma_start", source, source_indices)
    asm.check_access("memref.dma_start", target, target_indices)
    asm.check_access("memref.dma_start", tag, tag_indices)
    if (stride is None) != (elements_per_stride is None):
        raise ValueError("memref.dma_start requires both stride operands")
    (s, sty), (t, tty), (g, gty) = source, target, tag
    strided = f", {stride}, {elements_per_stride}" if stride is not None else ""
    return builder.create(f"memref.dma_start {s}[{_names(source_indices)}], {t}[{_names(target_indices)}], {num_elements}, "
                          f"{g}[{_names(tag_indices)}]{strided} : {sty}, {tty}, {gty}", results=0)


def dma_wait(builder, tag, tag_indices, num_elements):
    """memref.dma_wait: block until the DMA signalled on tag[tag_indices] has moved `num_elements`."""
    asm.check_access("memref.dma_wait", tag, tag_indices)
    g, ty = tag
    return builder.create(f"memref.dma_wait {g}[{_names(tag_indices)}], {num_elements} : {ty}", results=0)


# --- queries -------------------------------------------------------------------------------------------------------

def dim(builder, source, index):
    """memref.dim: the size of dim `index` (an index SSA value), as an index."""
    unpack_operands("memref.dim", (source,))
    s, ty = source
    name = builder.create(f"memref.dim {s}, {index} : {ty}")
    return Value(name, dtypes.index)


def rank(builder, memref):
    """memref.rank: the rank of `memref`, as an index."""
    unpack_operands("memref.rank", (memref,))
    m, ty = memref
    name = builder.create(f"memref.rank {m} : {ty}")
    return Value(name, dtypes.index)


def extract_aligned_pointer_as_index(builder, source):
    """memref.extract_aligned_pointer_as_index: the aligned base address of the buffer, as an index."""
    unpack_operands("memref.extract_aligned_pointer_as_index", (source,))
    s, ty = source
    return Value(builder.create(f"memref.extract_aligned_pointer_as_index {s} : {ty} -> index"), dtypes.index)


def extract_strided_metadata(builder, source, base_type):
    """memref.extract_strided_metadata: (base buffer, offset, sizes..., strides...); base_type is the rank-0 memref of the
    base buffer (memref<f32>, with the source's memory space)."""
    unpack_operands("memref.extract_strided_metadata", (source,))
    s, ty = source
    n = asm.rank(ty)
    types = [base_type, dtypes.index, *[dtypes.index] * (2 * n)]
    name = builder.create(f"memref.extract_strided_metadata {s} : {ty} -> {', '.join(types)}", results=len(types))
    return typed_results(name, types)


def assume_alignment(builder, memref, alignment):
    """memref.assume_alignment: the same buffer, with its base address promised to be a multiple of `alignment` bytes."""
    unpack_operands("memref.assume_alignment", (memref,))
    m, ty = memref
    asm.check_alignment("memref.assume_alignment", alignment)
    if alignment is None or alignment >= 2**31:
        raise ValueError("memref.assume_alignment requires a positive i32 alignment")
    name = builder.create(f"memref.assume_alignment {m}, {alignment} : {ty}")
    return Value(name, ty)


def distinct_objects(builder, operands):
    """memref.distinct_objects: the same buffers, promised not to alias one another; one result per operand."""
    operands = tuple(operands)
    _, types = unpack_operands("memref.distinct_objects", operands)
    name = builder.create(f"memref.distinct_objects {_names(v for v, _ in operands)} : {', '.join(t for _, t in operands)}",
                          results=len(operands))
    return typed_results(name, types)


# --- views and casts -----------------------------------------------------------------------------------------------

def cast(builder, source, result_type):
    """memref.cast: the same buffer under a compatible type (static <-> dynamic dims, ranked <-> unranked)."""
    unpack_operands("memref.cast", (source,))
    s, ty = source
    name = builder.create(f"memref.cast {s} : {ty} to {result_type}")
    return Value(name, result_type)


def memory_space_cast(builder, source, result_type):
    """memref.memory_space_cast: the same buffer in another memory space."""
    unpack_operands("memref.memory_space_cast", (source,))
    s, ty = source
    name = builder.create(f"memref.memory_space_cast {s} : {ty} to {result_type}")
    return Value(name, result_type)


def view(builder, source, byte_shift, sizes, result_type):
    """memref.view: a typed view of a 1-D i8 buffer starting `byte_shift` bytes in; one index per dynamic dim in `sizes`."""
    unpack_operands("memref.view", (source,))
    sizes = tuple(sizes)
    s, ty = source
    dst = asm.shape_and_element(result_type)[0]
    if len(sizes) != dst.count("?"):
        raise ValueError(f"memref.view expected {dst.count('?')} dynamic sizes, got {len(sizes)}")
    name = builder.create(f"memref.view {s}[{byte_shift}][{_names(sizes)}] : {ty} to {result_type}")
    return Value(name, result_type)


def subview(builder, source, offsets, sizes, strides, result_type):
    """memref.subview: the box of `source` at `offsets` with `sizes` and `strides`."""
    unpack_operands("memref.subview", (source,))
    offsets, sizes, strides = tuple(offsets), tuple(sizes), tuple(strides)
    s, ty = source
    if not asm.rank(ty) == len(offsets) == len(sizes) == len(strides):
        raise ValueError("memref.subview expects one offset, size and stride per source dimension")
    name = builder.create(f"memref.subview {s}{index_list(offsets)} {index_list(sizes)} {index_list(strides)} : {ty} to {result_type}")
    return Value(name, result_type)


def reinterpret_cast(builder, source, offset, sizes, strides, result_type):
    """memref.reinterpret_cast: the buffer of `source` under a new offset, sizes and strides."""
    unpack_operands("memref.reinterpret_cast", (source,))
    sizes, strides = tuple(sizes), tuple(strides)
    s, ty = source
    dst = asm.shape_and_element(result_type)[0]
    if "*" in dst or len(strides) != len(dst):
        raise ValueError("memref.reinterpret_cast requires one stride per ranked result axis")
    asm.check_output_shape("memref.reinterpret_cast", result_type, sizes)
    name = builder.create(f"memref.reinterpret_cast {s} to offset: {index_list([offset])}, sizes: {index_list(sizes)}, "
                          f"strides: {index_list(strides)} : {ty} to {result_type}")
    return Value(name, result_type)


def transpose(builder, source, permutation, result_type):
    """memref.transpose: dim d of the result is dim permutation[d] of `source` (a strided view, no copy)."""
    unpack_operands("memref.transpose", (source,))
    s, ty = source
    permutation = tuple(permutation)
    dims = [f"d{i}" for i in range(len(permutation))]
    perm = f"({', '.join(dims)}) -> ({', '.join(f'd{p}' for p in permutation)})"
    name = builder.create(f"memref.transpose {s} {perm} : {ty} to {result_type}")
    return Value(name, result_type)


def expand_shape(builder, source, reassociation, output_shape, result_type):
    """memref.expand_shape: dim i of `source` split into the result dims reassociation[i]; `output_shape` gives every result dim."""
    unpack_operands("memref.expand_shape", (source,))
    output_shape = tuple(output_shape)
    asm.check_output_shape("memref.expand_shape", result_type, output_shape)
    s, ty = source
    groups = [list(group) for group in reassociation]
    name = builder.create(f"memref.expand_shape {s} {groups} output_shape {index_list(output_shape)} : {ty} into {result_type}")
    return Value(name, result_type)


def collapse_shape(builder, source, reassociation, result_type):
    """memref.collapse_shape: the dims reassociation[i] of `source` merged into result dim i."""
    unpack_operands("memref.collapse_shape", (source,))
    s, ty = source
    groups = [list(group) for group in reassociation]
    name = builder.create(f"memref.collapse_shape {s} {groups} : {ty} into {result_type}")
    return Value(name, result_type)


def reshape(builder, source, shape, result_type):
    """memref.reshape: `source` under the shape held by the 1-D memref `shape`."""
    unpack_operands("memref.reshape", (source,))
    unpack_operands("memref.reshape", (shape,))
    name = builder.create(f"memref.reshape {source[0]}({shape[0]}) : {functional_type([source[1], shape[1]], [result_type])}")
    return Value(name, result_type)
