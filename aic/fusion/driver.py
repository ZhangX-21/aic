"""Read-only selection on operator regions. Only diagnostic snapshots inline MLIR."""
from copy import copy
from dataclasses import dataclass

from aic.core.linalg import ComputeGroup

from .common import FusionContext
from .registry import Priority, registry


@dataclass(frozen=True)
class FusionCandidate:
    kind: str
    priority: Priority
    root: int
    positions: tuple[int, ...]


@dataclass(frozen=True)
class FusionRequest:
    """Request a registered implementation over original operators. None means the whole block."""
    kind: str
    positions: tuple[int, ...] | None = None

    @classmethod
    def combine(cls, kind, *members):
        """Include all members of a previous candidate, never just its root."""
        positions = []
        for member in members:
            positions.extend(member.positions if isinstance(member, FusionCandidate) else (member,))
        return cls(kind, tuple(positions))

    def scope(self, ctx):
        if self.positions is None:
            return ctx.groups
        if any(type(i) is not int or not 0 <= i < len(ctx.groups) for i in self.positions):
            return ()
        return tuple(ctx.groups[i] for i in self.positions)


def _eligible(ctx, priority, root, chain, rule):
    if root not in chain or ctx.claimed.intersection(chain) or not ctx.is_legal(chain):
        return False
    if priority != Priority.SPECIAL:
        allowed = {"elementwise"}
        if ctx.family[root] == "gather":
            allowed.add("transform")
        if any(op != root and ctx.family[op] not in allowed for op in chain):
            return False
    return ((rule.can_schedule is None or rule.can_schedule(chain, ctx))
            and (rule.is_profitable is None or rule.is_profitable(chain, ctx)))


def discover(ctx, rules, *, special_enabled=True, request=None):
    """Yield eligible alternatives lazily. With no selection, alternatives may overlap."""
    scope = ctx.groups
    if request is not None:
        scope = request.scope(ctx)
        if not ctx.is_legal(scope):
            return
        # Bound collection, retaining the original users for closure checks.
        ctx = copy(ctx)
        ctx.claimed = ctx.claimed.union(set(ctx.groups).difference(scope))
    for priority in Priority:
        if priority == Priority.SPECIAL and not special_enabled:
            continue
        for root in scope:
            if root in ctx.claimed:
                continue
            for rule in rules.lookup(priority, ctx.kind[root], ctx.family[root]):
                if root in ctx.claimed:
                    break
                kind = rule.kind or ctx.kind[root]
                if request is not None and request.kind != kind:
                    continue
                chain = tuple(rule.match(root, ctx) or ())
                if request is not None and chain != scope:
                    continue
                if not _eligible(ctx, priority, root, chain, rule):
                    continue
                yield FusionCandidate(kind, priority, ctx.order[root], tuple(ctx.order[op] for op in chain))


def select(ctx, candidates):
    """Greedy selection also works on a materialized sequence of overlapping candidates."""
    selected = []
    for candidate in candidates:
        chain = tuple(ctx.groups[i] for i in candidate.positions)
        if ctx.claimed.intersection(chain):
            continue
        ctx.claimed.update(chain)
        selected.append(candidate)
    return tuple(selected)


def fuse_regions(mod, *, chip=None, rules=None, trace=None, special_enabled=True, request=None):
    """Select complete original calls. Explicit requests never fall through to another kind."""
    if rules is None:
        from . import special, iteration, embedding  # noqa: F401  populate the built-in registry
        rules = registry
    ctx = FusionContext(mod, chip, trace)
    candidates = discover(ctx, rules, special_enabled=special_enabled, request=request)
    selected = select(ctx, candidates)
    if trace is not None:
        trace.candidates = selected
        trace.chains = [(c.kind, tuple(trace.nodes[i] for i in c.positions))
                        for c in selected if c.priority == Priority.SPECIAL]
    return selected


def group_operators(operators, candidates):
    """Build the hierarchy without copying statements or changing their execution order."""
    groups = list(operators)
    for candidate in candidates:
        children = tuple(operators[i] for i in candidate.positions)
        members = tuple((child.kind, child.origin) for child in children)
        for i in candidate.positions[:-1]:
            groups[i] = None
        groups[candidate.positions[-1]] = ComputeGroup(
            candidate.kind, ",".join(child.origin for child in children),
            tuple(st for child in children for st in child.stmts), children[-1].outputs, members, children)
    return [group for group in groups if group is not None]


def _merge_chain(groups, kind):
    """Inline a proven closed chain into its final compute, preserving the final result ABI."""
    from mlir import ir

    members = tuple((ir.StringAttr(op.attributes["op_kind"]).value,
                     ir.StringAttr(op.attributes["origin"]).value) for op in groups)
    last = groups[-1]
    anchor = last.regions[0].blocks[0].operations[0]
    for group in groups[:-1]:
        *body, term = list(group.regions[0].blocks[0].operations)
        for result, value in zip(group.results, term.operands, strict=True):
            result.replace_all_uses_with(value)
        for op in body:
            op.operation.move_before(anchor)
        group.operation.erase()
    for op_kind_attr in list(last.attributes):
        if op_kind_attr.startswith("aic."):
            del last.attributes[op_kind_attr]
    last.attributes["op_kind"] = ir.StringAttr.get(kind)
    last.attributes["origin"] = ir.StringAttr.get(",".join(origin for _, origin in members))
    last.operation.verify()
    return members


def dump_selection(mod, candidates, directory):
    """Preserve the historical fused MLIR dump without erasing live operator boundaries."""
    from pathlib import Path
    from mlir import ir

    snapshot = ir.Module.parse(str(mod))
    groups = FusionContext(snapshot).groups
    for candidate in candidates:
        _merge_chain([groups[i] for i in candidate.positions], candidate.kind)
    snapshot.operation.verify()
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    (path / "1_fused.mlir").write_text(str(snapshot))
