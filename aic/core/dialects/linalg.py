"""Tensor-form Linalg operations with typed scalar region arguments."""

from .. import dtypes
from ..ir import asm
from ..ir.builder import Value, nested_region, operand_list, typed_results


def index(builder, axis):
    """Current coordinate along one generic iterator."""
    return Value(builder.create(f"linalg.index {axis} : index"), dtypes.index)


def iterator_types(rank, reduced_dims=()):
    reduced_dims = tuple(reduced_dims)
    if type(rank) is not int or rank < 0 or any(type(i) is not int or not 0 <= i < rank for i in reduced_dims):
        raise ValueError("invalid linalg iterator rank or reduction dimension")
    return ["reduction" if i in reduced_dims else "parallel" for i in range(rank)]


def _operands(pairs):
    return operand_list("linalg", pairs)


def yield_(builder, values):
    values = tuple(values)
    if any(not isinstance(v, Value) for v in values):
        raise TypeError("linalg.yield requires typed values")
    operands = operand_list("linalg.yield", ((v, v.ty) for v in values))
    builder.create(f"linalg.yield {operands}" if operands else "linalg.yield", results=0)


def generic(builder, inputs, outputs, indexing_maps, iterator_types, body, attrs=None):
    """Build a generic op from (SSA, tensor type) pairs and a scalar body callback."""
    inputs, outputs = tuple(inputs), tuple(outputs)
    operands = [*inputs, *outputs]
    if len(indexing_maps) != len(operands) or not outputs:
        raise ValueError("expected one map per operand and at least one output")
    types = [asm.element_type(ty) for _, ty in operands]

    def emit_body(region, *args):
        result = body(region, *args)
        values = result if isinstance(result, (tuple, list)) else (result,)
        if len(values) != len(outputs):
            raise ValueError("linalg.yield requires one value per output")
        yield_(region, values)

    args, lines, _ = nested_region(
        builder, emit_body, argument_prefix="bbarg", argument_types=types
    )
    lines.insert(0, asm.block_header(args, types))
    entries = [f"{key} = {value}" for key, value in (attrs or {}).items()]
    entries.append(f"indexing_maps = [{', '.join(indexing_maps)}]")
    entries.append(f"iterator_types = [{', '.join(map(asm.string, iterator_types))}]")
    ins = f" ins({_operands(inputs)})" if inputs else ""
    names = builder.create(
        f"linalg.generic {{{', '.join(entries)}}}{ins} outs({_operands(outputs)})",
        results=len(outputs),
        name_hint="g",
        region=lines,
        trailer=f" -> {', '.join(ty for _, ty in outputs)}",
    )
    return typed_results(names, [ty for _, ty in outputs])


def fill(builder, value, output):
    """Fill a tensor with a typed scalar."""
    if not isinstance(value, Value):
        raise TypeError("linalg.fill needs a typed scalar to print its input type")
    name = builder.create(
        f"linalg.fill ins({value} : {value.ty}) outs({_operands([output])}) -> {output[1]}"
    )
    return Value(name, output[1])


def _attributes(attrs):
    if not attrs:
        return ""
    return " {" + ", ".join(f"{k} = {v}" for k, v in attrs.items()) + "}"


def matmul(builder, lhs, rhs, output, *, batched=False, attrs=None):
    op = "batch_matmul" if batched else "matmul"
    name = builder.create(
        f"linalg.{op}{_attributes(attrs)} ins({_operands([lhs, rhs])}) "
        f"outs({_operands([output])}) -> {output[1]}"
    )
    return Value(name, output[1])


def transpose(builder, source, output, permutation, attrs=None):
    permutation = list(permutation)
    name = builder.create(
        f"linalg.transpose ins({_operands([source])}) outs({_operands([output])}) "
        f"permutation = {permutation}{_attributes(attrs)}"
    )
    return Value(name, output[1])
