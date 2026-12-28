"""Context-local adapters for third-party functions looked up by attribute."""
from contextlib import contextmanager
from contextvars import ContextVar
from threading import RLock


_lock = RLock()
_active = {}


class _Route:
    def __init__(self, owner, name):
        self.local = name in vars(owner)
        self.original = getattr(owner, name)
        self.current = ContextVar(name, default=self.original)
        self.users = 0

        def dispatch(*args, **kwargs):
            return self.current.get()(*args, **kwargs)

        self.dispatch = dispatch


def original(owner, name):
    with _lock:
        route = _active.get((id(owner), name))
        return route.original if route else getattr(owner, name)


@contextmanager
def override(owner, name, replacement):
    """Share only the dispatcher. Restore inherited methods by deleting the shadow."""
    key = id(owner), name
    with _lock:
        route = _active.get(key)
        if route is None:
            route = _Route(owner, name)
            setattr(owner, name, route.dispatch)
            _active[key] = route
        route.users += 1
        token = route.current.set(replacement)
    try:
        yield
    finally:
        route.current.reset(token)
        with _lock:
            route.users -= 1
            if not route.users:
                del _active[key]
                if vars(owner).get(name) is route.dispatch:
                    if route.local:
                        setattr(owner, name, route.original)
                    else:
                        delattr(owner, name)
