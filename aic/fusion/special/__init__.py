"""Discover built-in P0 definitions in deterministic order on first use."""
from importlib import import_module
from pkgutil import iter_modules

for info in sorted(iter_modules(__path__), key=lambda entry: entry.name):
    if not info.name.startswith("_"):
        import_module(f"{__name__}.{info.name}")
