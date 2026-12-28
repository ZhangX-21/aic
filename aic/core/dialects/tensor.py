"""Static ranked tensor construction."""

from ..ir import asm
from ..ir.builder import Value


def extract(builder, source, indices):
    asm.check_access("tensor.extract", source, indices)
    name, ty = source
    return Value(builder.create(f"tensor.extract {name}[{', '.join(indices)}] : {ty}"), asm.element_type(ty))


def empty(builder, result_type):
    if asm.type_name(result_type) != "tensor" or not result_type.rstrip().endswith(">"):
        raise TypeError(f"tensor.empty expected ranked tensor, got {result_type}")
    dims, _ = asm.shape_and_element(result_type)
    if "*" in dims or "?" in dims:
        raise ValueError(f"tensor.empty requires a static shape without dynamic sizes, got {result_type}")
    name = builder.create(f"tensor.empty() : {result_type}", name_hint="e")
    return Value(name, result_type)


def ranked_type(shape, element_type):
    if isinstance(shape, str):
        raise TypeError("expected a sequence of tensor dimensions")
    shape = tuple(shape)
    for dim in shape:
        if isinstance(dim, str) and dim == "?":
            continue
        if isinstance(dim, str) and dim.isascii() and dim.isdigit():
            dim = int(dim)
        if type(dim) is not int or not 0 <= dim < 2**63:
            raise ValueError(f"expected nonnegative tensor dimensions or ?, got {shape}")
    if not isinstance(element_type, str) or not element_type.strip():
        raise TypeError("tensor element type is required")
    return "tensor<" + "x".join([*map(str, shape), element_type]) + ">"


def reshape(builder, source, groups, result_type, *, output_shape=None):
    op = "collapse_shape" if output_shape is None else "expand_shape"
    groups = [list(g) for g in groups]
    shape = ""
    if output_shape is not None:
        output_shape = tuple(output_shape)
        asm.check_output_shape("tensor.expand_shape", result_type, output_shape)
        shape = f" output_shape {asm.index_list(output_shape)}"
    name = builder.create(
        f"tensor.{op} {source[0]} {groups}{shape} : {source[1]} into {result_type}"
    )
    return Value(name, result_type)


def extract_slice(builder, source, offsets, sizes, result_type):
    offsets, sizes = tuple(offsets), tuple(sizes)
    if not len(offsets) == len(sizes) == asm.rank(source[1]):
        raise ValueError("tensor.extract_slice offsets and sizes must match the source rank")
    strides = [1] * len(sizes)
    name = builder.create(
        f"tensor.extract_slice {source[0]}{asm.index_list(offsets)} {asm.index_list(sizes)} {strides} : {source[1]} to {result_type}"
    )
    return Value(name, result_type)
