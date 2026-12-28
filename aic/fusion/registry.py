"""Index rules by priority and either semantic kind or iteration family."""
from dataclasses import dataclass
from enum import IntEnum
from typing import Callable


class Priority(IntEnum):
    SPECIAL = 0
    COMPUTE = 1
    REDUCTION = 2
    ELEMENTWISE = 3


@dataclass(frozen=True)
class Pattern:
    kind: str | None
    match: Callable
    can_schedule: Callable | None
    is_profitable: Callable | None
    pattern: tuple[str, ...] | None = None


class Registry:
    def __init__(self):
        self._rules = {}

    def register(self, *, priority, root=None, root_kind=None, kind=None, pattern=None, optional_prefix=None,
                 can_schedule=None, is_profitable=None):
        """Exact roots precede families. Equal-priority alternatives retain registration order."""
        if pattern is not None:
            if (root or root_kind or not isinstance(pattern, tuple) or len(pattern) < 2
                    or not all(isinstance(k, str) and k for k in pattern)):
                raise ValueError("expected a chain of at least two kinds without another selector")
            root = pattern[0]
        if not isinstance(priority, Priority) or bool(root) == bool(root_kind):
            raise ValueError("expected Priority and exactly one of root or root_kind")
        if priority == Priority.SPECIAL and not kind:
            raise ValueError("special rules require a fused kind")
        variants = (pattern,)
        if optional_prefix is not None:
            if (not pattern or not isinstance(optional_prefix, tuple) or not optional_prefix
                    or not all(isinstance(k, str) and k for k in optional_prefix)
                    or optional_prefix[0] == root):
                raise ValueError("optional_prefix requires a nonempty prefix with a distinct root and a pattern")
            variants = (optional_prefix + pattern, pattern)

        def decorate(fn):
            name = kind or fn.__name__
            entries = {}
            for kinds in variants:
                key = priority, kinds[0] if kinds else root, root_kind
                if name in self._rules.get(key, {}):
                    raise ValueError(f"duplicate fusion rule {key}: {name}")
                match = fn
                if kinds:
                    def match(root, ctx, suffix=kinds[1:]):
                        chain = ctx.match_chain(root, *suffix)
                        return chain if chain and fn(chain, ctx) else None
                entries[key] = Pattern(kind, match, can_schedule, is_profitable, kinds)
            # Validate both roots before publishing either variant.
            for key, entry in entries.items():
                self._rules.setdefault(key, {})[name] = entry
            return fn

        return decorate

    def lookup(self, priority, root, root_kind):
        for key in ((priority, root, None), (priority, None, root_kind)):
            yield from self._rules.get(key, {}).values()


registry = Registry()
fuse = registry.register
