"""Compile-time selection. Candidates bind a callable or decline without executing it."""


class ImplementationRegistry:
    def __init__(self):
        self._entries = {}

    def register(self, kind, *, backend, route, priority=0, supports=None, admit=None):
        def decorate(fn):
            bucket = self._entries.setdefault((kind, backend, route), {})
            if fn.__name__ in bucket:
                raise ValueError(f"duplicate implementation for {kind}: {fn.__name__}")
            bucket[fn.__name__] = priority, fn, supports, admit
            return fn
        return decorate

    def bind(self, kind, *, backend, route, exact=False, **options):
        selectors = (kind,) if exact or kind is None else (kind, None)
        for selector in selectors:
            entries = self._entries.get((selector, backend, route), {})
            for _, candidate, supports, admit in sorted(entries.values(), key=lambda entry: entry[0]):
                if supports and not supports(**options):
                    continue
                if admit and not admit(**options):
                    continue
                bound = candidate(**options)
                if bound is not None:
                    return bound
        return None


implementations = ImplementationRegistry()
