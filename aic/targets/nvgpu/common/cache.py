"""Extract the typed call ABI for non-affine MLA tensor updates."""
import os
from functools import lru_cache

from mlir import ir

from aic.problems.mla.kvprep import KvPrepProblem
from aic.problems.mla.meta import MetaProblem
from aic.problems.mla.store import StoreProblem
from aic.importer.mla.cache import import_cache
from aic.core.errors import PolyUnsupported


def _candidate(fn, role):
    inputs = fn.type.inputs
    n, *width = ir.RankedTensorType(inputs[0]).shape
    attrs = fn.attributes
    if role == "rotate_pair":
        return n
    if role == "expand":
        return n, ir.RankedTensorType(fn.type.results[0]).shape[0]
    if role in ("paged", "mapped", "ragged"):
        rows, window = ir.RankedTensorType(fn.type.results[0]).shape
        return MetaProblem(rows, n, window, attrs["mla.page"].value)
    separate = role in ("parts", "quant")
    stride = 0 if separate else attrs["mla.cache_stride"].value
    loc = inputs[-2 if role == "prep_query" else -1]
    wide = not separate and ir.RankedTensorType(loc).element_type == ir.IntegerType.get_signless(64)
    if role in ("parts", "prep", "prep_query"):
        return KvPrepProblem(n, attrs["mla.stride"].value, width[0] - 576,
                             attrs["mla.eps"].value, stride, wide, separate)
    rope = 64 if role == "scatter" else attrs["mla.rope_stride"].value
    return StoreProblem(n, rope, 656 if separate else stride, wide)


def match_cache(module, role, *, regions=False):
    from aic.core.semantics import verify_module

    try:
        fn, = module.body.operations
        problem = _candidate(fn, role)
        verify_module(module, import_cache(role, problem, regions=regions))
        return problem
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, ir.MLIRError) as exc:
        raise PolyUnsupported("invalid MLA cache graph") from exc


@lru_cache(maxsize=256)
def _compile_cache(role, spec, regions):
    with ir.Context(), ir.Location.unknown():
        module = import_cache(role, spec, regions=regions)
        problem = match_cache(module, role, regions=regions)
        if problem != spec:
            raise ValueError("MLA call and matched operand layouts disagree")
        return problem


def cache_problem(role, spec, *, regions=None):
    if regions is None:
        regions = os.environ.get("AIC_COMPUTE_REGIONS") == "1"
    return _compile_cache(role, spec, regions)
