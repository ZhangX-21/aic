"""Validate the structure of a schedule before any implementation decodes it."""

from aic.core.errors import PolyUnsupported

from .ir import check_schema

# Repetition is legal across tile levels and across operands, never within a key.
_QUALIFIER = {"tile": "level", "promote": "operand", "fragment": "operand"}
_BASE = {"tile.block", "instr", "accumulate"}


def checked_ops(program, instructions):
    """Index exactly one supported instruction and its required operations.

    Each instruction maps to (required, optional) keys in addition to _BASE.
    The consumer uses this index directly, including for hand-written programs.
    """
    ops = {}
    for op, attrs in program.ops:
        check_schema(op, attrs)
        key = f"{op}.{attrs[_QUALIFIER[op]]}" if op in _QUALIFIER else op
        if key in ops:
            raise PolyUnsupported(f"sched: duplicate {key}")
        ops[key] = attrs
    instr = ops.get("instr", {}).get("op")
    if instr not in instructions:
        raise PolyUnsupported(f"sched: missing or unsupported instruction {instr!r}")
    required, optional = instructions[instr]
    required = _BASE | required
    missing = required - ops.keys()
    extra = ops.keys() - required - optional - {"constrain"}
    if missing or extra:
        raise PolyUnsupported(f"sched: {instr} missing {sorted(missing)}, unexpected {sorted(extra)}")
    for key, attrs in ops.items():
        if key.startswith("tile.") and any(n <= 0 for n in attrs["sizes"]):
            raise PolyUnsupported(f"sched: {key} dimensions must be positive")
        if key.startswith("promote.") and (attrs["stages"] < 0 or attrs["pad"] < 0 or attrs["vec"] < 1
                                           or attrs.get("swizzle", 0) not in (0, 1)):
            raise PolyUnsupported(f"sched: invalid {key} configuration")
    # The current templates do not enforce a custom register cap or minimum
    # occupancy in the assembler. Never accept a stronger explicit guarantee.
    limits = ops.get("constrain")
    if limits and (limits["min_blocks"] != 1 or limits["maxreg"] != 255):
        raise PolyUnsupported("sched: only min_blocks=1 and maxreg=255 are supported")
    return ops
