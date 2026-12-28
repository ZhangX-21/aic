"""Compatibility imports for statement-level callers. Region rules live in iteration.py."""
from aic.core.contraction import (  # noqa: F401
    _pointwise_epilogue,
    matmul_epilogue_for,
    _standalone_tail,
    epilogue_extras,
    match_standalone_matmul,
    match_contraction,
    match_batched_contraction,
)
