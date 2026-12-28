"""FX overloads registered by the category modules imported in aic.importer."""

import operator
from dataclasses import dataclass
from typing import Callable

import torch

from aic.policy import disabled_rewrites

from .common import node_dtype


@dataclass(frozen=True)
class OpSpec:
    fn: Callable | None = None
    tensors: int = 1  # leading operands checked by the driver, not the schema arity
    typed: bool = True  # False restricts standalone inputs to float32
    scalar_rhs: bool = False
    op_kind: str | None = None  # opt in to pure tensor region emission
    semantics: Callable | None = None
    region_if: Callable | None = None
    family: str | None = None
    bind: Callable | None = None
    binding_name: str | None = None
    fusion_only: bool = False

    def register(self, target):
        """Bind an existing import contract to an exact framework overload."""
        if not isinstance(target, (str, torch._ops.OpOverload)):
            raise TypeError("expected an exact framework overload")
        _register((target,), self)

    def overload(self):
        """Resolve only a caller that registered this same positional contract."""
        for target, spec in ATEN.items():
            if spec is self:
                resolved = _resolve(target) if isinstance(target, str) else target
                if isinstance(resolved, torch._ops.OpOverload):
                    return resolved
        return None


ATEN: dict[object, OpSpec] = {}


def _key(target):
    return str(target) if isinstance(target, torch._ops.OpOverload) else target


def _resolve(path):
    try:
        return operator.attrgetter(path)(torch.ops)
    except AttributeError:
        return None


def _register(targets, spec):
    # Keep concrete overload keys for existing callers. A deferred registration
    # and its concrete overload must still collide, including within one batch.
    seen = {_key(t) for t in ATEN}
    for target in targets:
        key = _key(target)
        if isinstance(target, str) and (key.count(".") != 2 or not all(key.split("."))):
            raise ValueError(f"expected namespace.op.overload, got {target!r}")
        if key in seen:
            raise ValueError(f"{target} lowered twice or already registered")
        seen.add(key)
    ATEN.update(dict.fromkeys(targets, spec))


def lookup(target):
    """Exact overload lookup even when the framework defined its schema after AIC."""
    if target is None:
        return None
    if isinstance(target, torch._ops.OpOverloadPacket) and str(target) + ".default" in ATEN:
        return lookup(target.default) if target.overloads() == ["default"] else None
    if target in ATEN:
        return ATEN[target]
    if isinstance(target, torch._ops.OpOverload):
        return ATEN.get(str(target))
    if isinstance(target, str):
        return ATEN.get(_resolve(target))
    # A framework may expose a Python callable in place of a dispatcher overload.
    # Resolve only exact identities and never cache an unavailable optional op.
    for path, spec in ATEN.items():
        if isinstance(path, str) and _resolve(path) is target:
            return spec
    return None


def lowering(target, *, regions=False):
    spec = lookup(target)
    return spec if spec is not None and spec.fn is not None and (regions or not spec.fusion_only) else None


def register(*targets, name=None):
    """Register a runtime-only resolver. A resolver returns a callable or declines."""
    def decorate(bind):
        _register(targets, OpSpec(bind=bind, binding_name=name or bind.__name__))
        return bind
    return decorate


def module_bindings(gm):
    """Resolve optional framework targets against this graph, without caching misses."""
    disabled = disabled_rewrites()
    bindings = {}
    for node in gm.graph.nodes:
        if node.op != "call_function":
            continue
        spec = lookup(node.target)
        if spec is None or spec.bind is None:
            continue
        if spec.binding_name in disabled:
            continue
        if (fn := spec.bind(node)) is not None:
            bindings[node] = fn
    return bindings


def lower(*targets, tensors=1, typed=True, scalar_rhs=False, body=False, op_kind=None, semantics=None,
          region_if=None, family=None, bind=None, name=None, fusion_only=False):
    """Register a lowering, or a unary elementwise body taking (region, value)."""
    def decorate(fn):
        if body:
            def wrapped(em, node, args):
                from .unary import unary
                return unary(em, args[0], fn, dtype=node_dtype(node, em, args))
        else:
            wrapped = fn

        spec = OpSpec(wrapped, tensors, typed, scalar_rhs, op_kind, semantics, region_if, family,
                      bind=bind, binding_name=name or (bind.__name__ if bind else None), fusion_only=fusion_only)
        _register(targets, spec)
        return fn

    return decorate
