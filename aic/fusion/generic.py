"""Compatibility imports for statement-level callers. Region rules live in iteration.py."""
from aic.core.statement_lowering import (  # noqa: F401
    plain_operands,
    statement_arrays,
    fill_before,
    _fusable,
    inline_pointwise_chain,
    _inline,
    _merge_duplicate_operands,
    fuse_elementwise,
)
