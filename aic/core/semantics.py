"""Compare extracted Linalg by dataflow, including non-dataclass annotations."""
from functools import lru_cache

from aic.core.errors import PolyUnsupported


def statement_key(program, st, array):
    """Normalize block arguments and local SSA names, preserving operand order."""
    names = {name: ("arg", i) for i, name in enumerate((*st.in_args, st.out_arg))}
    names.update(("%" + a.name, ("capture", array(a))) for a in st.captures)
    constants = dict(line.split(" = ", 1) for line in program.consts)

    def value(name):
        if name in names:
            return names[name]
        return ("constant", constants[name], program.float_constants.get(name),
                program.index_constants.get(name), program.integer_constants.get(name))

    def access(op):
        return (array(op.array) if op.array is not None else value(op.scalar_ssa), op.dims, op.off)

    # Walk dependencies from the yield, not the printer's order of independent
    # arithmetic. Keep every definition and distinguish shared vs duplicated work.
    definitions = {}
    available = set(names) | constants.keys()
    if len(names) != len(st.in_args) + 1 + len(st.captures) or len(st.in_args) != len(st.ins):
        raise PolyUnsupported("ambiguous scalar binding")
    for result, op, args, attrs in st.body:
        if result is None or result in available or not available.issuperset(args):
            raise PolyUnsupported("invalid scalar definition")
        available.add(result)
        definitions[result] = op, args, attrs
    body = []
    stack = [st.yield_name]
    while stack:
        result = stack.pop()
        if result in names or result in constants:
            continue
        op, args, attrs = definitions[result]
        pending = [v for v in args if v not in names and v not in constants]
        if pending:
            stack.append(result)
            stack.extend(reversed(pending))
        else:
            body.append((op, tuple(map(value, args)), attrs))
            names[result] = ("result", len(body))
    if len(body) != len(definitions):
        raise PolyUnsupported("unconsumed scalar computation")
    metadata = tuple({value(k): v for k, v in d.items()} for d in
                     (st.index_axes, st.float_predicates, st.integer_predicates, st.fastmath_flags, st.bitcast_types))
    return (st.ndim, st.bounds, st.iters, list(map(access, st.ins)), access(st.out), st.out_read,
            body, value(st.yield_name), tuple(map(array, st.captures)), metadata,
            set(map(value, st.nondefault_arith)), getattr(st, "scalar", None))


def _graph(p):
    arrays = {id(a): i for i, a in enumerate(p.arrays)}
    positions = {id(s): i for i, s in enumerate(p.stmts)}
    if (len(arrays) != len(p.arrays) or len(positions) != len(p.stmts)
            or len({a.name for a in p.arrays}) != len(arrays)):
        raise PolyUnsupported("repeated graph member")

    def index(a):
        return arrays[id(a)]

    def view(a):
        if not hasattr(a, "view"):
            return None
        base, offsets = a.view
        return index(base), offsets

    def group(g):
        return (g.kind, g.origin, g.members, g.attrs, tuple(positions[id(s)] for s in g.stmts),
                tuple(map(index, g.outputs)), tuple(map(group, g.children)))

    arguments = p.argument_indices() if p.copies else {}
    return (p.func_args, p.arg_info, p.consts, p.float_constants, p.integer_constants, p.index_constants,
            [(a.shape, a.dtype, a.strides, a.is_arg, a.ssa if a.is_arg else None, a.pinned, view(a),
              index(a.alias_of) if a.alias_of is not None else None) for a in p.arrays],
            [(getattr(s, "tag", None), statement_key(p, s, index)) for s in p.stmts],
            [(index(src), arguments[dst]) for src, dst in p.copies], list(map(group, p.groups)))


def verify_program(prog, reference):
    _verify(prog, _graph(reference))


def _verify(prog, expected):
    try:
        if _graph(prog) != expected:
            raise PolyUnsupported("incomplete computation or mismatched operands")
    except (KeyError, TypeError, ValueError, AttributeError, IndexError) as error:
        raise PolyUnsupported("invalid computation graph") from error


def reference_program(text, generalize=True):
    # Use the same extraction as the original import, without optional rewrites.
    from mlir import ir
    from mlir.passmanager import PassManager
    from aic.core.dialects.compute import register_dialect
    from aic.core.linalg import extract
    with ir.Context() as ctx:
        if '"aic.compute"' in text:
            register_dialect(ctx)
        module = ir.Module.parse(text)
        if generalize:
            PassManager.parse("builtin.module(linalg-generalize-named-ops)").run(module.operation)
        return extract(module)


@lru_cache(maxsize=64)
def _expected(text, generalize):
    # Only independent importer output enters the cache. Never retain a
    # caller-owned Program, even after a successful comparison.
    return _graph(reference_program(text, generalize))


def verify_import(prog, text, *, generalize=True):
    _verify(prog, _expected(text, generalize))


def verify_module(module, reference):
    """Preserve SSA captures, region yields and loop-carried tensor.insert updates."""
    module.operation.verify()
    if not module.operation.is_structurally_equivalent(reference.operation):
        raise PolyUnsupported("modified SSA computation or consumers")


def remember_selection(program, *, imported, call=None):
    """Seal driver-verified selections before handing mutable IR to a backend."""
    from copy import deepcopy
    from weakref import ref

    try:
        snapshot = deepcopy(_graph(program))
    except (KeyError, ValueError, AttributeError, TypeError, PolyUnsupported):
        return
    program._selection = ref(program), imported, snapshot, call


def current_selection(program, *, imported=False, call=None):
    proof = getattr(program, "_selection", None)
    if proof is None or proof[0]() is not program or (imported and not proof[1]):
        return False
    if call is not None and proof[3] != call:
        return False
    try:
        _verify(program, proof[2])
    except PolyUnsupported:
        return False
    return True


def selected_call(program):
    """Return the immutable import signature only while the program still matches."""
    return program._selection[3] if current_selection(program) else None


def module_contract(match):
    """Expose one verified function without dropping users or reordering stores."""
    from functools import wraps
    from mlir import ir

    @wraps(match)
    def check(source, *args, regions, **kwargs):
        try:
            with ir.Context() as ctx:
                if regions:
                    from aic.core.dialects.compute import register_dialect
                    register_dialect(ctx)
                module = ir.Module.parse(source)
                module.operation.verify()
                fn, = module.body.operations
                for problem, text in match(fn, *args, regions=regions, **kwargs):
                    expected = ir.Module.parse(text)
                    if module.operation.is_structurally_equivalent(expected.operation):
                        return problem
        except (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError, ir.MLIRError) as exc:
            raise PolyUnsupported(f"invalid {match.__name__} graph") from exc
        raise PolyUnsupported(f"{match.__name__}: modified computation, state or consumers")
    return check
