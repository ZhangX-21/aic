"""Static CUDA launch limits shared by NVIDIA lowering paths."""

from aic.core.errors import PolyUnsupported


def checked_grid(x, y=1, z=1):
    grid = (x, y, z)
    if any(type(n) is not int or not 1 <= n <= limit
           for n, limit in zip(grid, (2**31 - 1, 65535, 65535))):
        raise PolyUnsupported(f"invalid CUDA grid {grid}")
    return grid


def require_integers(*values):
    """Discrete dimensions must not accept floats or Python's bool subclass."""
    if any(type(value) is not int for value in values):
        raise PolyUnsupported(f"expected integer dimensions, got {values!r}")


def require_flags(*values):
    if any(type(value) is not bool for value in values):
        raise PolyUnsupported(f"expected boolean flags, got {values!r}")
