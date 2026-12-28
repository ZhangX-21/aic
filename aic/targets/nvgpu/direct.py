"""Select a Direct implementation only for a complete, proven region."""

import os

from aic.core.implementations import implementations
from aic.core.semantics import current_selection

# The generic fallback also handles ungrouped contractions.
from .matmul import direct as _matmul_direct  # noqa: F401


def compile_direct(program, inputs, dump_dir=None, *, page=None, complete_kind=None, warps=None,
                   policy_scalar=None, imported_group=None):
    """Only a complete, proven region can select a specialized whole-function ABI."""
    groups = getattr(program, "groups", ())
    if os.getenv("AIC_COMPILE_MODE") == "poly":
        return None
    kind = groups[0].kind if len(groups) == 1 and groups[0].stmts == tuple(program.stmts) else None
    if complete_kind is not None and (kind != complete_kind or not groups[0].members):
        return None
    if imported_group is not None and not current_selection(program, imported=True):
        return None
    # Register only the specialized family matched by this complete graph.
    if kind == "mhc_tail":
        from .sm100 import hc_tail  # noqa: F401
    elif kind in ("indexer_k_prepare", "indexer_q_prepare"):
        from .sm100.mla import indexer  # noqa: F401

    options = {} if page is None else {"page": page}
    if kind in ("mhc_tail", "matmul", "addmm") and groups[0] is imported_group:
        options["imported_root"] = imported_group
    if policy_scalar is not None:
        options["policy_scalar"] = policy_scalar
    if warps is not None:
        options["warps"] = warps
    return implementations.bind(
        kind, backend="nvgpu", route="direct" if page is None else "paged_store",
        program=program, inputs=inputs, dump_dir=dump_dir, exact=complete_kind is not None, **options,
    )
