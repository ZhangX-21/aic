"""Builders for the vector dialect ops (third_party/llvm-project/mlir/include/mlir/Dialect/Vector/IR/VectorOps.td), one per op,
printed in the op's assemblyFormat (contract, outerproduct, transfer_read / transfer_write and mask as VectorOps.cpp prints
them).

Operands are SSA names; memory operands (base memrefs, masks, pass-through vectors) are (ssa, type) pairs, as in memref.py, since
the formats print their types. Positions and indices mixing constants and SSA values are DynamicIndexLists: [0, "%i"].
Combining kinds are their keywords: "add", "mul", "minnumf", "maxsi", "and", ... Indexing maps are affine_map texts
(affine_map.py builds them).
"""

import math
import sys

from ..dtypes import index
from ..ir import asm
from ..ir.asm import string
from ..ir.builder import (
    BoundDialect, OpBuilder, Value, check_operands, current_block, operand_list, run_block, typed_results, unpack_operands,
)


class _MaskBody(OpBuilder):
    """Retain the result count even when the callback discards the returned SSA values."""

    result_count = None


def _maskable(builder, text, *types, supports_passthru=False):
    block = current_block(builder)
    if isinstance(block, _MaskBody) and block.has_passthru and not supports_passthru:
        raise ValueError("vector.mask inner operation does not support passthru")
    names = builder.create(text, results=len(types))
    if isinstance(block, _MaskBody):
        block.result_count = len(types)
    return typed_results(names, types)


def on(builder):
    """This dialect bound to `builder`: vector.on(builder).fma(a, b, c, ty) is vector.fma(builder, a, b, c, ty)."""
    return BoundDialect(sys.modules[__name__], builder)


def _alignment(alignment):
    asm.check_alignment("vector", alignment)
    return f" alignment = {alignment}" if alignment else ""


def _bool(value):
    return "true" if value else "false"


def _int_list(values):
    return f"[{', '.join(str(v) for v in values)}]"


def _fastmath(fastmath):
    return f" fastmath<{fastmath}>" if fastmath is not None else ""


# --- creation, casts and shape -------------------------------------------------------------------------------------

def vscale(builder):
    """vector.vscale: the runtime multiple of the scalable vector dims (index)."""
    name = builder.create("vector.vscale")
    return Value(name, index)


def step(builder, result_type):
    """Successive indices in a rank-one index or signless integer vector."""
    name = builder.create(f"vector.step : {result_type}")
    return Value(name, result_type)


def broadcast(builder, source, source_type, result_type):
    name = builder.create(f"vector.broadcast {source} : {source_type} to {result_type}")
    return Value(name, result_type)


def bitcast(builder, source, source_type, result_type):
    name = builder.create(f"vector.bitcast {source} : {source_type} to {result_type}")
    return Value(name, result_type)


def shape_cast(builder, source, source_type, result_type):
    name = builder.create(f"vector.shape_cast {source} : {source_type} to {result_type}")
    return Value(name, result_type)


def type_cast(builder, memref, result_type):
    """vector.type_cast: memref ((ssa, type)) of a static shape viewed as a 0-d memref of one vector."""
    unpack_operands("vector.type_cast", (memref,))
    name = builder.create(f"vector.type_cast {memref[0]} : {memref[1]} to {result_type}")
    return Value(name, result_type)


def transpose(builder, vector, permutation, ty, result_type):
    name = builder.create(f"vector.transpose {vector}, {_int_list(permutation)} : {ty} to {result_type}")
    return Value(name, result_type)


def from_elements(builder, elements, result_type):
    elements = tuple(elements)
    count = math.prod(map(int, asm.shape_and_element(result_type)[0]))
    if len(elements) != count:
        raise ValueError(f"vector.from_elements expected {count} elements, got {len(elements)}")
    name = builder.create(f"vector.from_elements {', '.join(elements)} : {result_type}")
    return Value(name, result_type)


def to_elements(builder, source, source_type):
    """vector.to_elements: the elements of source, one result each (row-major)."""
    count = math.prod(int(d) for d in asm.shape_and_element(source_type)[0])
    names = builder.create(f"vector.to_elements {source} : {source_type}", results=count)
    return typed_results(names, [asm.element_type(source_type)] * count)


def _mask_shape(op, sizes, result_type):
    count = max(1, asm.rank(result_type))
    if len(sizes) != count:
        raise ValueError(f"{op} expected {count} sizes, got {len(sizes)}")


def constant_mask(builder, mask_dim_sizes, result_type):
    """vector.constant_mask: the leading mask_dim_sizes (ints) of each dim set."""
    mask_dim_sizes = tuple(mask_dim_sizes)
    _mask_shape("vector.constant_mask", mask_dim_sizes, result_type)
    name = builder.create(f"vector.constant_mask {_int_list(mask_dim_sizes)} : {result_type}")
    return Value(name, result_type)


def create_mask(builder, mask_dim_sizes, result_type):
    """vector.create_mask: the leading mask_dim_sizes (index SSA values) of each dim set."""
    mask_dim_sizes = tuple(mask_dim_sizes)
    _mask_shape("vector.create_mask", mask_dim_sizes, result_type)
    name = builder.create(f"vector.create_mask {', '.join(mask_dim_sizes)} : {result_type}")
    return Value(name, result_type)


# --- element and slice access --------------------------------------------------------------------------------------

def extract(builder, source, position, source_type, result_type):
    """vector.extract: the element / subvector of source at `position` (ints and index SSA names)."""
    position = tuple(position)
    return Value(builder.create(f"vector.extract {source}{asm.index_list(position)} : {result_type} from {source_type}"), result_type)


def insert(builder, value, dest, position, value_type, dest_type):
    position = tuple(position)
    name = builder.create(f"vector.insert {value}, {dest} {asm.index_list(position)} : {value_type} into {dest_type}")
    return Value(name, dest_type)


def extract_strided_slice(builder, source, offsets, sizes, strides, source_type, result_type):
    offsets, sizes, strides = tuple(offsets), tuple(sizes), tuple(strides)
    if not len(offsets) == len(sizes) == len(strides):
        raise ValueError("vector.extract_strided_slice requires one offset and stride per size")
    name = builder.create(f"vector.extract_strided_slice {source} offsets = {_int_list(offsets)}, sizes = {_int_list(sizes)}, "
                          f"strides = {_int_list(strides)} : {source_type} to {result_type}")
    return Value(name, result_type)


def insert_strided_slice(builder, value, dest, offsets, strides, value_type, dest_type):
    offsets, strides = tuple(offsets), tuple(strides)
    if len(offsets) != asm.rank(dest_type) or len(strides) != asm.rank(value_type):
        raise ValueError("vector.insert_strided_slice requires destination offsets and source strides")
    name = builder.create(f"vector.insert_strided_slice {value}, {dest} offsets = {_int_list(offsets)}, "
                          f"strides = {_int_list(strides)} : {value_type} into {dest_type}")
    return Value(name, dest_type)


def scalable_extract(builder, source, position, source_type, result_type):
    name = builder.create(f"vector.scalable.extract {source}[{position}] : {result_type} from {source_type}")
    return Value(name, result_type)


def scalable_insert(builder, value, dest, position, value_type, dest_type):
    name = builder.create(f"vector.scalable.insert {value}, {dest}[{position}] : {value_type} into {dest_type}")
    return Value(name, dest_type)


def shuffle(builder, v1, v2, mask, v1_type, v2_type=None):
    """vector.shuffle: lanes of the concatenation v1 ++ v2 picked by `mask` (ints)."""
    mask = list(mask)
    dims, elem = asm.shape_and_element(v1_type)
    shape = "x".join([str(len(mask)), *dims[1:], elem])
    name = builder.create(f"vector.shuffle {v1}, {v2} {_int_list(mask)} : {v1_type}, {v2_type or v1_type}")
    return Value(name, f"vector<{shape}>")


def interleave(builder, lhs, rhs, ty, result_type):
    name = builder.create(f"vector.interleave {lhs}, {rhs} : {ty} -> {result_type}")
    return Value(name, result_type)


def deinterleave(builder, source, source_type, result_type):
    """vector.deinterleave: (even lanes, odd lanes), each of result_type."""
    name = builder.create(f"vector.deinterleave {source} : {source_type} -> {result_type}", results=2)
    return typed_results(name, [result_type, result_type])


# --- arithmetic and reductions -------------------------------------------------------------------------------------

def fma(builder, lhs, rhs, acc, ty):
    name = builder.create(f"vector.fma {lhs}, {rhs}, {acc} : {ty}")
    return Value(name, ty)


def reduction(builder, kind, vector, vector_type, result_type, acc=None, fastmath=None):
    """vector.reduction: `kind` over all lanes of vector (combined with acc when given)."""
    shown = f", {acc}" if acc else ""
    text = (f"vector.reduction <{kind}>, {vector}{shown}{_fastmath(fastmath)} : {vector_type} into {result_type}")
    return _maskable(builder, text, result_type)


def multi_reduction(builder, kind, source, acc, reduction_dims, source_type, result_type, fastmath=None):
    """vector.multi_reduction: `kind` over the dims `reduction_dims` of source, combined with acc."""
    text = (f"vector.multi_reduction <{kind}>, {source}, {acc}{_fastmath(fastmath)} {_int_list(reduction_dims)} : "
            f"{source_type} to {result_type}")
    return _maskable(builder, text, result_type)


def scan(builder, kind, source, initial_value, reduction_dim, inclusive, source_type, initial_type):
    """vector.scan: (the prefix `kind` of source along reduction_dim, the accumulated value)."""
    name = builder.create(f"vector.scan <{kind}>, {source}, {initial_value} reduction_dim = {reduction_dim}, "
                          f"inclusive = {_bool(inclusive)} : {source_type}, {initial_type}", results=2)
    return typed_results(name, [source_type, initial_type])


def contract(builder, lhs, rhs, acc, lhs_type, rhs_type, result_type, indexing_maps, iterator_types, kind="add", fastmath=None):
    """vector.contract: acc + sum over the "reduction" iterators of lhs * rhs; iterator_types: "parallel" / "reduction"."""
    attrs = [f"fastmath = #arith.fastmath<{fastmath}>"] if fastmath is not None else []
    attrs += [f"indexing_maps = [{', '.join(indexing_maps)}]",
              f"iterator_types = [{', '.join(string(t) for t in iterator_types)}]", f"kind = #vector.kind<{kind}>"]
    text = (f"vector.contract {{{', '.join(attrs)}}} {lhs}, {rhs}, {acc} : {lhs_type}, {rhs_type} into {result_type}")
    return _maskable(builder, text, result_type)


def outerproduct(builder, lhs, rhs, lhs_type, rhs_type, acc=None, kind="add"):
    """vector.outerproduct of lhs and rhs (a vector, or a scalar for an AXPY), accumulated into acc with `kind`."""
    dims, elem = asm.shape_and_element(lhs_type)
    other = asm.shape_and_element(rhs_type)[0] if asm.type_name(rhs_type) == "vector" else []
    result_type = "vector<" + "x".join([*dims, *other, elem]) + ">"
    shown = f", {acc} {{kind = #vector.kind<{kind}>}}" if acc else ""
    text = (f"vector.outerproduct {lhs}, {rhs}{shown} : {lhs_type}, {rhs_type}")
    return _maskable(builder, text, result_type)


# --- memory --------------------------------------------------------------------------------------------------------

def _load_store_options(alignment, nontemporal):
    return _alignment(alignment) + (" nontemporal = true" if nontemporal else "")


def load(builder, base, indices, result_type, alignment=None, nontemporal=False):
    """vector.load of result_type from base ((memref ssa, type)) at `indices`."""
    asm.check_access("vector.load", base, indices)
    name = builder.create(f"vector.load {base[0]}{asm.index_list(indices)}{_load_store_options(alignment, nontemporal)} : "
                          f"{base[1]}, {result_type}")
    return Value(name, result_type)


def store(builder, value, base, indices, value_type, alignment=None, nontemporal=False):
    asm.check_access("vector.store", base, indices)
    return builder.create(f"vector.store {value}, {base[0]}{asm.index_list(indices)}{_load_store_options(alignment, nontemporal)} : "
                          f"{base[1]}, {value_type}", results=0)


def maskedload(builder, base, indices, mask, pass_thru, result_type, alignment=None):
    """vector.maskedload: the lanes of mask ((ssa, type)) loaded from base, the others from pass_thru ((ssa, type))."""
    asm.check_access("vector.maskedload", base, indices)
    unpack_operands("vector.maskedload", (mask, pass_thru))
    name = builder.create(f"vector.maskedload {base[0]}{asm.index_list(indices)}, {mask[0]}, {pass_thru[0]}{_alignment(alignment)} : "
                          f"{base[1]}, {mask[1]}, {pass_thru[1]} into {result_type}")
    return Value(name, result_type)


def maskedstore(builder, base, indices, mask, value, alignment=None):
    asm.check_access("vector.maskedstore", base, indices)
    unpack_operands("vector.maskedstore", (mask, value))
    return builder.create(f"vector.maskedstore {base[0]}{asm.index_list(indices)}, {mask[0]}, {value[0]}{_alignment(alignment)} : "
                          f"{base[1]}, {mask[1]}, {value[1]}", results=0)


def expandload(builder, base, indices, mask, pass_thru, result_type, alignment=None):
    """vector.expandload: consecutive elements from base into the lanes of mask, pass_thru elsewhere."""
    asm.check_access("vector.expandload", base, indices)
    unpack_operands("vector.expandload", (mask, pass_thru))
    name = builder.create(f"vector.expandload {base[0]}{asm.index_list(indices)}, {mask[0]}, {pass_thru[0]}{_alignment(alignment)} : "
                          f"{base[1]}, {mask[1]}, {pass_thru[1]} into {result_type}")
    return Value(name, result_type)


def compressstore(builder, base, indices, mask, value, alignment=None):
    asm.check_access("vector.compressstore", base, indices)
    unpack_operands("vector.compressstore", (mask, value))
    return builder.create(f"vector.compressstore {base[0]}{asm.index_list(indices)}, {mask[0]}, {value[0]}{_alignment(alignment)} : "
                          f"{base[1]}, {mask[1]}, {value[1]}", results=0)


def gather(builder, base, offsets, indices, mask, pass_thru, result_type, alignment=None):
    """vector.gather: lane i from base[offsets + indices[i]] where mask[i]; indices / mask / pass_thru are (ssa, type) pairs."""
    asm.check_access("vector.gather", base, offsets)
    unpack_operands("vector.gather", (indices, mask, pass_thru))
    name = builder.create(f"vector.gather {base[0]}{asm.index_list(offsets)} [{indices[0]}], {mask[0]}, {pass_thru[0]}"
                          f"{_alignment(alignment)} : {base[1]}, {indices[1]}, {mask[1]}, {pass_thru[1]} into {result_type}")
    return Value(name, result_type)


def scatter(builder, base, offsets, indices, mask, value, alignment=None, result_type=None):
    """vector.scatter; result_type: the updated tensor when base is a tensor."""
    asm.check_access("vector.scatter", base, offsets)
    unpack_operands("vector.scatter", (indices, mask, value))
    tensor = asm.type_name(base[1]) == "tensor"
    if tensor != (result_type is not None):
        raise TypeError("vector.scatter requires a result only for tensor destinations")
    result = f" -> {result_type}" if tensor else ""
    name = builder.create(f"vector.scatter {base[0]}{asm.index_list(offsets)} [{indices[0]}], {mask[0]}, {value[0]}"
                          f"{_alignment(alignment)} : {base[1]}, {indices[1]}, {mask[1]}, {value[1]}{result}",
                          results=1 if tensor else 0)
    return Value(name, result_type) if tensor else name


def _check_transfer(builder, op, mask, vector_type, base_type, in_bounds):
    if mask is not None and isinstance(current_block(builder), _MaskBody):
        raise ValueError(f"vector.mask cannot wrap an already masked {op}")
    if in_bounds is not None:
        element = asm.element_type(base_type)
        rank = asm.rank(vector_type) - (asm.rank(element) if asm.type_name(element) == "vector" else 0)
        if len(in_bounds) != rank or any(type(x) is not bool for x in in_bounds):
            raise ValueError(f"{op} requires one in_bounds boolean per transfer dimension")


def _transfer_attrs(in_bounds, permutation_map):
    attrs = []
    if in_bounds and any(in_bounds):
        attrs.append(f"in_bounds = [{', '.join(_bool(b) for b in in_bounds)}]")
    if permutation_map:
        attrs.append(f"permutation_map = {permutation_map}")
    return f" {{{', '.join(attrs)}}}" if attrs else ""


def transfer_read(builder, base, indices, padding, result_type, mask=None, in_bounds=None, permutation_map=None):
    """vector.transfer_read of result_type from base ((ssa, type)) at `indices`; padding fills the out-of-bounds lanes;
    permutation_map: an affine_map text, omitted for the minor identity."""
    asm.check_access("vector.transfer_read", base, indices)
    in_bounds = tuple(in_bounds) if in_bounds is not None else None
    _check_transfer(builder, "vector.transfer_read", mask, result_type, base[1], in_bounds)
    shown = f", {mask}" if mask else ""
    text = (f"vector.transfer_read {base[0]}[{', '.join(indices)}], {padding}{shown}"
            f"{_transfer_attrs(in_bounds, permutation_map)} : {base[1]}, {result_type}")
    return _maskable(builder, text, result_type, supports_passthru=True)


def transfer_write(builder, value, base, indices, value_type, mask=None, in_bounds=None, permutation_map=None):
    """vector.transfer_write; returns the updated tensor when base is a tensor."""
    asm.check_access("vector.transfer_write", base, indices)
    in_bounds = tuple(in_bounds) if in_bounds is not None else None
    _check_transfer(builder, "vector.transfer_write", mask, value_type, base[1], in_bounds)
    shown = f", {mask}" if mask else ""
    text = (f"vector.transfer_write {value}, {base[0]}[{', '.join(indices)}]{shown}"
            f"{_transfer_attrs(in_bounds, permutation_map)} : {value_type}, {base[1]}")
    types = (base[1],) if asm.type_name(base[1]) == "tensor" else ()
    return _maskable(builder, text, *types)


# --- masking, printing, terminator ---------------------------------------------------------------------------------

def mask(builder, mask_value, mask_type, body, result_types=(), passthru=None):
    """vector.mask: the one op body(region_builder) emits, executed under mask_value; the mask's results replace the op's."""
    result_types = tuple(result_types)
    if passthru is not None:
        check_operands("vector.mask passthru", (passthru,), result_types)
    region = _MaskBody(builder)
    region.has_passthru = passthru is not None
    returned = run_block(region, body)
    if len(region.lines) != 1:
        raise ValueError("vector.mask requires one single-line operation")
    names, sep, inner = region.lines[0].partition(" = ")
    if not names.startswith("%") or not sep:
        names, inner = "", region.lines[0]
    actual = region.result_count
    if actual is None:
        if inner.startswith("vector."):
            raise ValueError("vector.mask requires a maskable vector operation")
        # Other dialects can expose the masked operation's typed results directly.
        values = returned if isinstance(returned, (list, tuple)) else (() if returned is None else (returned,))
        if any(not isinstance(v, Value) for v in values) or ", ".join(values) != names:
            raise ValueError("vector.mask requires the typed results of the inner operation")
        actual = len(values)
    if actual != len(result_types):
        raise ValueError(f"vector.mask expected {len(result_types)} results, got {actual}")
    shown = f", {passthru}" if passthru else ""
    results = f" -> {', '.join(result_types)}" if result_types else ""
    names = builder.create(f"vector.mask {mask_value}{shown} {{ {inner} }} : {mask_type}{results}", results=len(result_types))
    return typed_results(names, result_types)


def print_(builder, source=None, ty=None, punctuation=None, text=None):
    """vector.print of source (with its type ty), or of the punctuation (comma / newline / open / close / no_punctuation) or
    the string `text` alone."""
    parts = [f"{source} : {ty}" if source else "", f"str {string(text)}" if text is not None else "",
             f"punctuation <{punctuation}>" if punctuation else ""]
    return builder.create(" ".join(["vector.print", *(p for p in parts if p)]), results=0)


def yield_(builder, values=()):
    """vector.yield; values: (ssa, type) pairs."""
    operands = operand_list("vector.yield", values)
    return builder.create(f"vector.yield {operands}" if operands else "vector.yield", results=0)
