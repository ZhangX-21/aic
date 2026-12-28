"""Whole-call match, including both destination layouts and all consumers."""
from mlir import ir

from aic.core.semantics import module_contract
from aic.problems.hca.postmix import HcaPostmixProblem
from aic.importer.hca.postmix import import_postmix


@module_contract
def match_postmix(fn, *, regions):
    x, _, freq, _, codes, _ = fn.type.inputs
    tokens, _, _ = ir.MemRefType(x).shape
    rows, _ = ir.MemRefType(freq).shape
    first, second, width = ir.MemRefType(codes).shape
    # T == G has identical shapes. The SSA row permutation disambiguates it.
    for gm, groups, count in ((True, first, second), (False, second, first)):
        if tokens == count and min(tokens, rows, groups) > 0 and groups * width == 64 * 512 and 64 % groups == 0:
            p = HcaPostmixProblem(tokens, groups, gm)
            yield p, import_postmix(p, rows, regions=regions)
