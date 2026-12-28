"""Pieces of MLIR's textual syntax the dialect builders share (the counterpart of OpAsmPrinter's helpers), and the parts of a
type text they need: the element type and the shape of a shaped type (tensor, memref, vector)."""

import re

from ..dtypes import FLOAT_WIDTHS, int1


def type_name(ty):
    """The leading type name, independent of whitespace before its parameters."""
    return ty.partition("<")[0].strip()


def numeric_element(ty, *, memref=False):
    """Unwrap the containers allowed by elementwise operations and selected casts."""
    name = type_name(ty)
    if name in ("vector", "tensor") or (memref and name == "memref"):
        return element_type(ty)
    return ty


def float_width(ty):
    """Element width used to select native LLVM encodings."""
    try:
        return FLOAT_WIDTHS[numeric_element(ty)]
    except KeyError as exc:
        raise TypeError(f"Unknown floating-point width for {ty}") from exc


def index_list(values):
    """A DynamicIndexList: static ints and index SSA names, `[0, %i, 4]`."""
    return f"[{', '.join(str(v) for v in values)}]"


def string(text):
    """A string literal as MLIR prints it (llvm::printEscapedString): `"` and non-printable bytes as \\XX, `\\` as \\\\."""
    out = []
    for byte in text.encode():
        ch = chr(byte)
        if ch == "\\":
            out.append("\\\\")
        elif 0x20 <= byte < 0x7F and ch != '"':
            out.append(ch)
        else:
            out.append(f"\\{byte:02X}")
    return '"' + "".join(out) + '"'


def functional_type(operand_types, result_types):
    """functional-type(operands, results): `(T0, T1) -> R`, `(T0) -> (R0, R1)`, `() -> ()`."""
    results = result_types[0] if len(result_types) == 1 else f"({', '.join(result_types)})"
    return f"({', '.join(operand_types)}) -> {results}"


def block_header(arguments, types):
    """The entry block line of a region that prints its arguments: `^bb0(%arg1: f32, %arg2: index):`."""
    return f"^bb0({', '.join(f'{a}: {t}' for a, t in zip(arguments, types, strict=True))}):"


def split_top_level(text, separator=","):
    """`text` split at the separators outside <>, (), [] and {}."""
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        if ch in "<([{":
            depth += 1
        elif ch in ">)]}" and not (ch == ">" and i and text[i - 1] == "-"):
            depth -= 1
        elif ch == separator and depth == 0:
            parts.append(text[start:i].strip())
            start = i + 1
    parts.append(text[start:].strip())
    return parts


def _shape_fields(ty):
    """Split shape and optional layout/space without assuming a fixed prefix length."""
    return split_top_level(ty[ty.index("<") + 1:ty.rindex(">")])


def shape_and_element(shaped_type):
    """The dims and the element type of a ranked shaped type: memref<4x?xf32, 3> -> (["4", "?"], float32),
    vector<[4]x8xi1> -> (["[4]", "8"], int1), tensor<f32> -> ([], float32)."""
    return _parse_shape(_shape_fields(shaped_type)[0])


def _parse_shape(shape):
    dims, depth, start = [], 0, 0
    for i, ch in enumerate(shape):
        if ch in "<([":
            depth += 1
        elif ch in ">)]":
            depth -= 1
        elif ch == "x" and depth == 0:
            dim = shape[start:i].strip()
            if dim.isdigit() or dim in ("?", "*", "") or dim.startswith("["):
                dims.append(dim)
                start = i + 1
    element = shape[start:].strip()
    if not element or element[0] in "+-0123456789" or any(
        not d or d.isdecimal() and int(d) >= 2**63 for d in dims
    ):
        raise ValueError(f"invalid dimensions or element type in {shape}")
    return dims, element


def element_type(shaped_type):
    """The element type of a ranked shaped type: tensor<4x8xbf16> -> bf16, memref<2xvector<4xf32>> -> vector<4xf32>."""
    return shape_and_element(shaped_type)[1]


def rank(shaped_type):
    """The rank of a ranked shaped type: tensor<4x?xf32> -> 2, memref<f32> -> 0."""
    return len(shape_and_element(shaped_type)[0])


def scalable_axes(ty):
    """Positions of the scalable dimensions of a vector. Scalars have none."""
    if "[" not in ty or type_name(ty) != "vector":
        return ()
    dims, _ = shape_and_element(ty)
    return tuple(i for i, dim in enumerate(dims) if dim.startswith("["))


def _layout_symbols(layout):
    """Count declared symbols, leaving opaque layout aliases to the MLIR context."""
    if layout.startswith("affine_map"):
        header = layout.partition("->")[0]
        symbols = re.search(r"\[([^]]*)\]", header)
        return len(split_top_level(symbols[1])) if symbols and symbols[1].strip() else 0
    if layout.startswith("strided"):
        return layout.count("?")
    if layout.startswith("#") and not layout.startswith("#gpu.address_space"):
        return None
    return 0


def check_allocation(op, ty, sizes, symbols=()):
    """Check the dynamic dimensions and layout operands as independent index lists."""
    if type_name(ty) != "memref" or not ty.rstrip().endswith(">"):
        raise TypeError(f"{op} requires a ranked memref, got {ty}")
    fields = _shape_fields(ty)
    dims, _ = _parse_shape(fields[0])
    if "*" in dims:
        raise TypeError(f"{op} requires a ranked memref, got {ty}")
    dynamic = dims.count("?")
    if len(sizes) != dynamic:
        raise ValueError(f"{op} expected {dynamic} dynamic sizes, got {len(sizes)}")
    count = _layout_symbols(fields[1]) if len(fields) > 1 else 0
    if count is not None and len(symbols) != count:
        raise ValueError(f"{op} expected {count} layout symbols, got {len(symbols)}")


def check_output_shape(op, ty, sizes):
    """Expanded shapes contain one static integer or dynamic index per result axis."""
    dims, _ = shape_and_element(ty)
    if len(dims) != len(sizes):
        raise ValueError(f"{op} requires one size per result dimension")


def check_alignment(op, alignment):
    if alignment is not None and (type(alignment) is not int or not 0 < alignment < 2**63
                                  or alignment & (alignment - 1)):
        raise ValueError(f"{op} alignment must be a positive power of two, got {alignment}")


def memref_metadata(op, ty, *, unranked=False):
    """Return dimensions, element, memory space and (offset, strides). None denotes unknown layout/space."""
    if type_name(ty) != "memref" or not ty.rstrip().endswith(">"):
        raise TypeError(f"{op} expected memref, got {ty}")
    shape, *fields = _shape_fields(ty)
    dims, element = _parse_shape(shape)
    if "*" in dims and not unranked:
        raise TypeError(f"{op} requires ranked memref, got {ty}")
    layout = fields[0] if fields else ""
    space = "0"
    if fields and not layout.startswith(("affine_map", "strided")):
        if len(fields) == 1 and layout.startswith("#") and not layout.startswith("#gpu.address_space"):
            return dims, element, None, None
        if len(fields) == 1:
            space, layout = layout, ""
    if len(fields) > 1:
        space = fields[-1]
    if "*" in dims:
        return dims, element, space, None
    if not layout:
        strides = []
        stride = 1
        for dim in reversed(dims):
            strides.append(stride)
            stride = None if dim == "?" or stride is None else int(dim) * stride
        return dims, element, space, (0, strides[::-1])
    match = re.fullmatch(r"strided<\s*\[([^]]*)\]\s*(?:,\s*offset:\s*(-?\d+|\?))?\s*>", layout)
    if not match:
        return dims, element, space, None
    def number(text):
        return None if text.strip() == "?" else int(text)
    strides = [number(d) for d in match[1].split(",") if d.strip()]
    if len(strides) != len(dims):
        raise ValueError(f"{op} requires one stride per dimension")
    return dims, element, space, (number(match[2] or "0"), strides)


def check_access(op, source, indices):
    """Check the base and one index SSA operand per dimension."""
    count = rank(source[1])
    if len(indices) != count:
        raise ValueError(f"{op} expected {count} indices, got {len(indices)}")


def mask_type(ty):
    """Comparison results retain the container shape and replace its element with i1."""
    if type_name(ty) not in ("vector", "tensor"):
        return int1
    element = element_type(ty)
    start = ty.index(element, ty.index("<") + 1)
    return ty[:start] + int1 + ty[start + len(element):]


def matrix_shape(shape, rank):
    """Normalize static matrix dimensions before printing NVVM or NVGPU attributes."""
    dims = tuple(shape)
    if len(dims) != rank or any(type(d) is not int or d <= 0 for d in dims):
        raise ValueError(f"expected {rank} positive matrix dimensions, got {dims}")
    return dims


def generic_op(name, operands, signature):
    """Print an imported generic MLIR op with its original attribute and type suffix."""
    return f'{string(name)}({", ".join(operands)}) {signature}'


def float_attr(value, ty):
    """Print a typed float with enough digits for the MLIR parser to round once."""
    return f"{float(value):.17e} : {ty}"
