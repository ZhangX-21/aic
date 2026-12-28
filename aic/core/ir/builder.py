"""The op builder of a region (the counterpart of mlir::OpBuilder) and the dialect binding the bodies use.

A body receives an OpBuilder and calls the dialect builders with it; each builder appends one op and returns the SSA name of
its result, so a body never spells a result name:

    arith_ops, math_ops = arith.on(builder), math.on(builder)
    one = arith_ops.const(1.0)
    e = math_ops.exp(arith_ops.negf(x))          # arith_ops.negf(x) is arith.negf(builder, x)

The importer's Emitter (aic/importer/common.py) implements the same `create`, at function level, so every dialect builder
works on either. This module uses only the standard library, so the dialect modules (../dialects/arith.py, math.py, ...) and any stage of
aic can import it.
"""

import collections
from contextlib import contextmanager


class Value(str):
    """An SSA name that retains its MLIR type while remaining usable in assembly strings."""

    __slots__ = ("ty",)

    def __new__(cls, name, ty):
        value = super().__new__(cls, name)
        value.ty = ty
        return value

    def __getnewargs__(self):
        return str(self), self.ty


def check_operands(op, values, types):
    """Check parallel lists and SSA representation without comparing type spellings."""
    if len(values) != len(types):
        raise ValueError(f"{op} expected {len(types)} values, got {len(values)}")
    for i, value in enumerate(values):
        if not isinstance(value, str):
            raise TypeError(f"{op} operand {i} expected an SSA name, got {value!r}")


def unpack_operands(op, pairs):
    """Validate paired operands once, including one-shot iterators."""
    names, types = [], []
    for i, pair in enumerate(pairs):
        if isinstance(pair, str) or len(pair) != 2:
            raise ValueError(f"{op} operand {i} expected an (SSA, type) pair")
        name, ty = pair
        if not isinstance(ty, str) or not ty:
            raise TypeError(f"{op} operand {i} requires an explicit type")
        names.append(name)
        types.append(ty)
    check_operands(op, names, types)
    return names, types


def operand_list(op, pairs):
    """Print the parallel lists only after checking their complete signature."""
    names, types = unpack_operands(op, pairs)
    return f"{', '.join(names)} : {', '.join(types)}" if names else ""


def region_operands(op, values, types):
    """Pair callback results only after checking the complete terminator signature."""
    check_operands(op, values, types)
    return list(zip(values, types, strict=True))


def typed_results(names, types):
    """Keep create()'s scalar / tuple convention for typed op results."""
    if len(types) == 1:
        if not isinstance(names, str):
            raise ValueError("a single result requires a scalar SSA name")
        return Value(names, types[0])
    if isinstance(names, str):
        raise ValueError("multiple or zero results require a sequence of SSA names")
    return tuple(Value(name, ty) for name, ty in zip(names, types, strict=True))


def op_lines(names, text, region=None, trailer="", other_regions=()):
    """The text of one op: `names = text`, and for an op with a region the region's lines (already indented relative to the
    op, starting with the block header) between `{` and `}trailer`, as `linalg.generic ... { ^bb0(...): ... } -> T`. An op with
    more regions lists the others as (separator, lines), each printed `}separator{`: (" else ", lines) for scf.if, (" do ", lines)
    for scf.while. An op without results (no names) prints without `names =`."""
    head = f"{', '.join(names)} = {text}" if names else text
    if region is None:
        return [head + trailer]
    lines = [head + " {", *region]
    for separator, region_lines in other_regions:
        lines += ["}" + separator + "{", *region_lines]
    return lines + ["}" + trailer]


class _Scope:
    """Lexical definitions and the regions that still precede the next insertion point."""

    def __init__(self, parent=None):
        self.parent = parent
        self.names = set()
        self.pending = []
        self.nested = set()
        self.closed = False

    def contains(self, name):
        """All definitions under a block whose owning operation is still being built."""
        return name in self.names or name in self.nested or any(c.contains(name) for c in self.pending)

    def check(self, names):
        if self.closed:
            raise ValueError("cannot emit into a closed block")
        if any(not isinstance(n, str) or not n.startswith("%") or len(n) < 2 for n in names):
            raise ValueError("expected SSA names starting with %")
        if len(set(names)) != len(names) or any(c.contains(n) for c in self.pending for n in names):
            raise ValueError(f"duplicate SSA definition in visible scope: {names}")
        scope = self
        while scope is not None:
            if scope.names.intersection(names):
                raise ValueError(f"duplicate SSA definition in visible scope: {names}")
            scope = scope.parent


class OpBuilder:
    """Collect one block. Automatic numbering is function-wide, explicit names are lexical."""

    def __init__(self, parent=None, *, same_scope=False):
        self.lines = []
        if isinstance(parent, OpBuilder):
            self.counts = parent.counts
            self._taken = parent._taken
            self._scope = parent._scope if same_scope else _Scope(parent._scope)
        else:
            self.counts = collections.Counter()
            self._taken = set()
            self._scope = _Scope()

    def _insertion_point(self):
        return self

    def has_definitions(self):
        return bool(self._insertion_point()._scope.names)

    def reserve(self, names):
        """Reserve externally assigned names for this region and its children."""
        names = tuple(names)
        scope = self._insertion_point()._scope
        scope.check(names)
        scope.names.update(names)
        self._taken.update(names)

    def fresh(self, prefix="r"):
        block = self._insertion_point()
        name = block._next_name(prefix)
        block._scope.names.add(name)
        return name

    def _next_name(self, prefix):
        """Consume a number. Only successful emission publishes an op's definitions."""
        if self._scope.closed:
            raise ValueError("cannot emit into a closed block")
        while True:
            self.counts[prefix] += 1
            name = f"%{prefix}{self.counts[prefix]}"
            if name not in self._taken:
                self._taken.add(name)
                return name

    def _enter_region(self, names):
        """Switch an incremental builder to a child block after validating its bindings."""
        child = OpBuilder(self)
        child.reserve(names)
        parent = self.lines
        self.lines, self._scope = child.lines, child._scope
        return parent

    def _leave_region(self, parent):
        """Close this block and restore the enclosing insertion point."""
        self.lines = parent
        self._scope.closed = True
        self._scope = self._scope.parent

    def create(self, text, results=1, name_hint=None, region=None, trailer="", other_regions=()):
        """Append the op `text` (without its result names); return the result name, or a tuple of `results` names (empty for an
        op without results)."""
        if type(results) is not int or results < 0:
            raise ValueError("expected a nonnegative integer result count")
        target = self._insertion_point()
        if target._scope.closed:
            raise ValueError("cannot emit into a closed block")
        names = [target._next_name("r") for _ in range(results)]
        target._append(names, text, region, trailer, other_regions)
        return names[0] if results == 1 else tuple(names)

    def _append(self, names, text, region, trailer, other_regions, binding=None):
        other_regions = tuple(other_regions)
        lines = op_lines(names, text, region, trailer, other_regions)
        definitions = names
        if binding is not None:
            definitions = binding._scope.names
            self._scope.check(definitions)
            self.lines.extend(binding.lines)
        self.lines.extend(lines)
        self._scope.names.update(definitions)
        # Only a committed operation can put definitions under an ancestor.
        if region is not None and self._scope.parent is not None:
            for block in (region, *(other for _, other in other_regions)):
                if isinstance(block, _RegionLines):
                    self._scope.nested.update(block.definitions)


class _RegionLines(list):
    """Keep the completed block's local definitions with its text until emission."""

    def __init__(self, region):
        super().__init__("  " + line for line in region.lines)
        self.definitions = region._scope.names | region._scope.nested


def current_block(builder):
    """Return the block owning dialect state, even for a preassigned result."""
    return builder._insertion_point() if isinstance(builder, OpBuilder) else builder


@contextmanager
def region_group(parent):
    """Keep all siblings visible to outer insertions until their operation is ready."""
    block = current_block(parent)
    scope = block._scope if isinstance(block, OpBuilder) else None
    if not isinstance(parent, NamedResults):
        parent = block
    if scope is not None:
        if scope.closed:
            raise ValueError("cannot emit into a closed block")
        start = len(scope.pending)
        if parent._scope is not scope:
            scope.pending.append(parent._scope)

    def build(body, *args, **kwargs):
        region = OpBuilder(parent)
        if scope is not None:
            scope.pending.append(region._scope)
        return _build_region(region, body, *args, **kwargs)

    try:
        yield build
    finally:
        if scope is not None:
            del scope.pending[start:]


def nested_region(parent, body, argument_count=0, argument_prefix="arg", *, argument_types=None, argument_names=None):
    """Build the single block of a region of an op being created through `parent` (an OpBuilder or the Emitter).

    body(region_builder, *block_arguments) emits the block's ops and returns what its terminator takes: a name, a tuple of names,
    or None. Returns (block_arguments, lines, yielded): the argument names (fresh `argument_prefix` names, for the op to print in
    its header or a ^bb0 line), the ops indented for op_lines, and the yielded names as a tuple."""
    with region_group(parent) as build:
        return build(body, argument_count, argument_prefix, argument_types=argument_types, argument_names=argument_names)


def run_block(region, body, *arguments):
    """The block stops accepting operations when its callback returns or fails."""
    try:
        return body(region, *arguments)
    finally:
        region._scope.closed = True


def _build_region(region, body, argument_count=0, argument_prefix="arg", *, argument_types=None, argument_names=None):
    if type(argument_count) is not int or argument_count < 0:
        raise ValueError("expected a nonnegative block argument count")
    if argument_types is not None:
        if isinstance(argument_types, str):
            raise TypeError("block argument types must be a sequence of types")
        argument_types = tuple(argument_types)
        if argument_count and argument_count != len(argument_types):
            raise ValueError("block argument count and types differ")
    if argument_names is not None:
        if argument_types is None or isinstance(argument_names, str):
            raise ValueError("explicit block arguments require a sequence of names and types")
        check_operands("block arguments", argument_names, argument_types)
        region.reserve(argument_names)
        arguments = [Value(name, ty) for name, ty in zip(argument_names, argument_types, strict=True)]
    elif argument_types is None:
        arguments = [region.fresh(argument_prefix) for _ in range(argument_count)]
    else:
        arguments = [Value(region.fresh(argument_prefix), ty) for ty in argument_types]
    # Only the local block is discarded on failure. Outer ops and pooled constants may already exist.
    yielded = run_block(region, body, *arguments)
    if yielded is None:
        yielded = ()
    elif not isinstance(yielded, (tuple, list)):
        yielded = (yielded,)
    return arguments, _RegionLines(region), tuple(yielded)


class BoundDialect:
    """A dialect module bound to an OpBuilder: arith.on(builder).addf(a, b) calls arith.addf(builder, a, b)."""

    def __init__(self, module, builder):
        self.module = module
        self.builder = builder

    def __getattr__(self, name):
        fn = getattr(self.module, name)
        return lambda *args, **kwargs: fn(self.builder, *args, **kwargs)


class NamedResults(OpBuilder):
    """Stage a single named op and its auxiliary operations until create() commits them.

    A plain list is accepted for standalone assembly without an enclosing builder.
    """

    def __init__(self, lines, names):
        if isinstance(names, str):
            raise ValueError("expected distinct result names")
        if isinstance(lines, OpBuilder):
            owner = current_block(lines)
        else:
            owner = OpBuilder()
            owner.lines = lines
        super().__init__(owner)
        self._owner = owner
        self.names = tuple(names)
        owner._scope.check(self.names)
        # Keep automatic allocations away from the requested results, but commit
        # no definition to the owner until the complete operation is available.
        self._taken.update(self.names)
        self._scope.names.update(self.names)

    def _insertion_point(self):
        if self._scope.closed:
            raise ValueError("a named result binding can only emit one operation")
        if self._owner._scope is not self._scope.parent or self._scope.parent.closed:
            raise ValueError("binding belongs to a closed or different block")
        return self._owner

    def create(self, text, results=1, name_hint=None, region=None, trailer="", other_regions=()):
        block = self._insertion_point()
        if type(results) is not int or results != len(self.names):
            self.lines.clear()
            self._scope.names = set(self.names)
            raise ValueError("result names and op arity differ")
        block._append(self.names, text, region, trailer, other_regions, binding=self)
        self._scope.closed = True
        return self.names[0] if results == 1 else self.names


def auxiliary_builder(builder):
    """Materialize operands without consuming a preassigned result name."""
    if isinstance(builder, NamedResults):
        builder._insertion_point()
        auxiliary = OpBuilder(builder, same_scope=True)
        auxiliary.lines = builder.lines
        return auxiliary
    return builder


def passthrough(builder, value):
    """A folded operation defines no SSA result to bind."""
    if isinstance(builder, NamedResults):
        raise ValueError("cannot bind a result to a folded operation")
    return value
