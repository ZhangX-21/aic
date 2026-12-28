"""Builders for the builtin dialect ops (third_party/llvm-project/mlir/include/mlir/IR/BuiltinOps.td): module and
unrealized_conversion_cast, printed in their assemblyFormat. builtin.module is written `module`, as MLIR prints it; the cast
keeps its `builtin.` prefix, since the unqualified name only parses where no other default dialect applies (inside a
func.func body the parser tries func.unrealized_conversion_cast and fails).

module carries the top-level region: body(region_builder) emits its ops (func.func, gpu.module, llvm.func, ...); the region
has no terminator.
"""

import sys

from ..ir.builder import BoundDialect, check_operands, nested_region, operand_list, typed_results


def on(builder):
    """This dialect bound to `builder`: builtin.on(builder).module(body) is builtin.module(builder, body)."""
    return BoundDialect(sys.modules[__name__], builder)


def dense_splat(value):
    """DenseElementsAttr literal with the same scalar value in every lane."""
    return f"dense<{value}>"


def module(builder, body, sym_name=None, attrs=None, visibility=None):
    """module [@sym_name]; attrs: the `attributes {...}` entries {name: attribute text, None for a unit attribute}, such as
    {"gpu.container_module": None}; visibility: the sym_visibility of a named module ("private")."""
    _, lines, returned = nested_region(builder, body)
    check_operands("builtin.module", returned, ())
    head = "module" + (f" @{sym_name}" if sym_name else "")
    if visibility:
        head += f' <sym_visibility = "{visibility}">'
    if attrs:
        head += " attributes {" + ", ".join(k if v is None else f"{k} = {v}" for k, v in attrs.items()) + "}"
    return builder.create(head, results=0, region=lines)


def unrealized_conversion_cast(builder, inputs, result_types):
    """builtin.unrealized_conversion_cast of `inputs` ((ssa, type) pairs) to `result_types`; returns the results."""
    if isinstance(result_types, str):
        raise TypeError("expected a sequence of result types")
    result_types = tuple(result_types)
    if not result_types or any(not isinstance(ty, str) or not ty.strip() for ty in result_types):
        raise ValueError("builtin.unrealized_conversion_cast requires nonempty result types")
    operands = operand_list("builtin.unrealized_conversion_cast", inputs)
    shown = f"{operands} " if operands else ""
    names = builder.create(f"builtin.unrealized_conversion_cast {shown}to {', '.join(result_types)}", results=len(result_types))
    return typed_results(names, result_types)
