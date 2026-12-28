"""Independent CUDA graph routing and per-kernel tiling policies."""

import os
from enum import Enum


class CompileMode(str, Enum):
    AUTO = "auto"
    DIRECT = "direct"
    POLY = "poly"


class TilingMode(str, Enum):
    DEFAULT = "default"
    MANUAL = "manual"
    HEURISTIC = "heuristic"
    ISL = "isl"
    AUTOTUNE = "autotune"


def vectorization_enabled():
    return os.getenv("AIC_VEC", "1") == "1"


def compile_mode():
    return CompileMode(os.getenv("AIC_COMPILE_MODE", CompileMode.AUTO.value))


def tiling_mode():
    return TilingMode(os.getenv("AIC_TILING_MODE", TilingMode.DEFAULT.value))


def manual_override(key, *, required=True):
    """Keep legacy overrides in default mode. Explicit automatic modes reject stale overrides."""
    value = os.getenv(key)
    mode = tiling_mode()
    if value and mode not in (TilingMode.DEFAULT, TilingMode.MANUAL):
        raise ValueError(f"{key} conflicts with AIC_TILING_MODE={mode.value}")
    if required and mode == TilingMode.MANUAL and not value:
        raise ValueError(f"AIC_TILING_MODE=manual requires {key}")
    return value


def selector(default):
    """AIC_SELECT historically controls only tensor-core GEMM selectors."""
    mode = tiling_mode()
    if mode == TilingMode.DEFAULT:
        legacy = os.getenv("AIC_SELECT")
        return TilingMode(legacy) if legacy in (TilingMode.HEURISTIC, TilingMode.ISL) else default
    return mode
