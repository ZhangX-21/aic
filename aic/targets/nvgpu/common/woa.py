"""Require the full grouped contraction, scale indexing and sole destination."""
from mlir import ir

from aic.core.semantics import module_contract
from aic.problems.hca.woa import WoAProblem
from aic.importer.hca.woa import import_woa


@module_contract
def match_woa(fn, *, regions):
    activation, _, weight, _, _ = fn.type.inputs
    x = ir.MemRefType(activation)
    groups, tokens, k = x.shape
    _, n, _ = ir.MemRefType(weight).shape
    strides, _ = x.get_strides_and_offset()
    p = WoAProblem(groups, n, k, tokens, strides[1])
    yield p, import_woa(p, regions=regions)
