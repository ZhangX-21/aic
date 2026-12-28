"""SSA edges of pure aic.compute regions in one function block."""
from mlir import ir

from .axis import AxisRelation, relation


class FusionContext:
    def __init__(self, mod, chip=None, trace=None):
        self.mod = mod
        self.chip = chip
        self.block = mod.body.operations[0].regions[0].blocks[0]
        self.groups = tuple(op.operation for op in self.block.operations if op.operation.name == "aic.compute")
        self.trace = trace
        self.fx = {} if trace is None else dict(zip(self.groups, trace.nodes, strict=True))
        self.kind = {op: ir.StringAttr(op.attributes["op_kind"]).value for op in self.groups}
        self.family = {op: self.attr(op, "family") or "opaque" for op in self.groups}
        self.order = {op: i for i, op in enumerate(self.groups)}
        self._users = {op: set() for op in self.groups}
        self._sources = {op: set() for op in self.groups}
        self.external = set()
        self.claimed = set()
        for op in self.groups:
            for result in op.results:
                for use in result.uses:
                    user = use.owner.operation
                    while user is not None and user not in self.order:
                        user = user.parent
                    if user is None:
                        self.external.add(op)
                    else:
                        self._users[op].add(user)
                        self._sources[user].add(op)

    @staticmethod
    def attr(op, name):
        key = "aic." + name
        if key in op.attributes and isinstance(op.attributes[key], ir.StringAttr):
            return ir.StringAttr(op.attributes[key]).value
        return None

    def consumers(self, op):
        return tuple(sorted(self._users[op], key=self.order.get))

    def producers(self, op):
        return tuple(sorted(self._sources[op], key=self.order.get))

    def axis_relation(self, source, consumer):
        if (source not in self._sources[consumer] or len(source.results) != 1
                or len(consumer.results) != 1):
            return AxisRelation.UNKNOWN
        src, dst = source.results[0].type, consumer.results[0].type
        if not isinstance(src, ir.RankedTensorType) or not isinstance(dst, ir.RankedTensorType):
            return AxisRelation.UNKNOWN
        return relation(src.shape, dst.shape, self.family[consumer])

    def collect(self, root, *, upstream=False):
        """Collect a closed linear chain. External tensor inputs are not producers."""
        if len(root.results) != 1:
            return None
        chain = [root]
        while chain[-1] not in self.external:
            users = self.consumers(chain[-1])
            if (len(users) != 1 or users[0] in self.claimed or self.family[users[0]] != "elementwise"
                    or len(users[0].results) != 1):
                break
            edge = self.axis_relation(chain[-1], users[0])
            if edge != AxisRelation.IDENTITY and not (
                    edge == AxisRelation.BROADCAST and self.family[root] != "contraction"):
                break
            chain.append(users[0])
        while upstream:
            sources = self.producers(chain[0])
            if len(sources) != 1:
                break
            source = sources[0]
            if (source in self.claimed or self.family[source] != "elementwise" or len(source.results) != 1
                    or source in self.external or self.consumers(source) != (chain[0],)):
                break
            if self.axis_relation(source, chain[0]) not in (
                    AxisRelation.REDUCE, AxisRelation.IDENTITY, AxisRelation.BROADCAST):
                break
            chain.insert(0, source)
        return tuple(chain)

    def match_chain(self, root, *kinds):
        chain = [root]
        for kind in kinds:
            users = self.consumers(chain[-1])
            if len(users) != 1 or self.kind[users[0]] != kind:
                return None
            chain.append(users[0])
        return tuple(chain)

    def is_legal(self, chain):
        """Only the final operation may expose results beyond the candidate."""
        members = set(chain)
        if len(chain) < 2 or len(members) != len(chain) or not members <= self.order.keys():
            return False
        if tuple(sorted(chain, key=self.order.get)) != chain:
            return False
        return all(op not in self.external and self._users[op] and self._users[op] <= members
                   for op in chain[:-1])


def _walk(op):
    yield op
    for region in op.regions:
        for block in region.blocks:
            for child in block.operations:
                yield from _walk(child.operation)


def captures(chain):
    """External SSA values in first-use order, including nested tensor.extract operands."""
    local = set()
    external = {}
    for group in chain:
        for op in _walk(group):
            local.update(op.results)
            for region in op.regions:
                for block in region.blocks:
                    local.update(block.arguments)
            for value in op.operands:
                if value not in local:
                    external[value] = None
    return tuple(external)


def _isolated(chain):
    """Clone into a scratch function so equivalence compares bindings as well as bodies."""
    from mlir.dialects import func

    inputs = captures(chain)
    mod = ir.Module.create()
    with ir.InsertionPoint(mod.body):
        fn = func.FuncOp("candidate", ([v.type for v in inputs], [v.type for v in chain[-1].results]))
    block = fn.add_entry_block()
    mapping = dict(zip(inputs, block.arguments, strict=True))
    with ir.InsertionPoint(block):
        for group in chain:
            clone = group.clone()
            for op in _walk(clone.operation):
                for i, value in enumerate(op.operands):
                    if value in mapping:
                        op.operands[i] = mapping[value]
            mapping.update(zip(group.results, clone.results, strict=True))
        func.ReturnOp([mapping[v] for v in chain[-1].results])
    return mod


def equivalent_chain(lhs, rhs):
    with ir.Location.unknown():
        return _isolated(lhs).operation.is_structurally_equivalent(
            _isolated(rhs).operation, ir.OperationEquivalenceFlags.IGNORE_LOCATIONS)


def equivalent_source(ctx, groups, text):
    """A local proof covers captured SSA values, a whole graph also covers stores."""
    reference = ir.Module.parse(text)
    if groups != ctx.groups:
        return equivalent_chain(groups, FusionContext(reference).groups)
    return ctx.mod.operation.is_structurally_equivalent(
        reference.operation, ir.OperationEquivalenceFlags.IGNORE_LOCATIONS)


def module_layouts(ctx, count, outputs):
    """Read static positional inputs, excluding destination buffers."""
    args = ctx.block.arguments
    if len(args) != count + outputs or any(not isinstance(arg.type, ir.MemRefType) for arg in args):
        return None
    layouts = []
    for arg in list(args)[:count]:
        ty = ir.MemRefType(arg.type)
        strides, offset = ty.get_strides_and_offset()
        if not ty.has_static_shape or offset or min(strides, default=0) < 0:
            return None
        layouts.append((tuple(ty.shape), tuple(strides)))
    return tuple(layouts)


def equivalent_module(ctx, groups, reference, types, outputs):
    """Check the full positional ABI. Only standalone IR needs a second Lower."""
    import torch
    from aic.importer import UnsupportedOp, import_fx

    if groups != ctx.groups:
        return False
    layouts = module_layouts(ctx, len(types), outputs)
    if layouts is None:
        return False
    if ctx.trace is not None and ctx.trace.signature is not None:
        return ctx.trace.signature == ctx.trace.graph_signature(reference)
    inputs = [torch.empty_strided(shape, strides, device="meta", dtype=dtype)
              for (shape, strides), dtype in zip(layouts, types, strict=True)]
    try:
        text, _ = import_fx(reference, inputs, strided=True, compute_regions=True)
    except UnsupportedOp:
        return False
    return equivalent_source(ctx, groups, text)
