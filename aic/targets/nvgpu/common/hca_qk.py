"""Match the whole standalone call before canonicalization can drop extra users."""
from mlir import ir

from aic.core.semantics import module_contract
from aic.problems.hca.qk import QkProblem
from aic.importer.hca.qk import import_qk


@module_contract
def match_qk(fn, *, regions):
    kv, q, _ = fn.type.inputs
    keys, width = ir.MemRefType(kv).shape
    heads, _ = ir.MemRefType(q).shape
    problem = QkProblem(keys, heads, width)
    if min(keys, heads, width) > 0:
        yield problem, import_qk(problem, regions=regions)
