"""AIC compiler entry points. Logical problem descriptions need no backend."""

__all__ = ["aic_backend", "compile_special_regions"]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from . import backend

    value = getattr(backend, name)
    globals()[name] = value
    return value
