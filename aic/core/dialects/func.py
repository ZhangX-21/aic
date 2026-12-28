"""Destination-passing functions for imported tensor programs."""


def func(builder, name, arguments, body, *, emit_c_interface=False):
    """Define a void function with named arguments and a single entry block."""
    arguments = tuple(arguments)
    if len({name for name, _ in arguments}) != len(arguments):
        raise ValueError("func.func requires distinct argument names")
    for arg, ty in arguments:
        if not isinstance(arg, str) or not arg.startswith("%") or len(arg) < 2:
            raise ValueError(f"func.func invalid SSA argument name {arg!r}")
        if not isinstance(ty, str) or not ty.strip():
            raise TypeError("func.func requires a type for each argument")
    signature = ", ".join(f"{arg}: {ty}" for arg, ty in arguments)
    attrs = " attributes {llvm.emit_c_interface}" if emit_c_interface else ""
    return builder.create(
        f"func.func @{name}({signature}){attrs}",
        results=0,
        region=[*("  " + line for line in body), "  return"],
    )
