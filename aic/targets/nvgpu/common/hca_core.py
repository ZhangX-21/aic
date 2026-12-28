"""Verify both data and state transitions of a whole HCA rank."""
from mlir import ir

from aic.core.semantics import module_contract
from aic.problems.hca.core import CoreProblem
from aic.importer.hca.core import import_core


@module_contract
def match_core(fn, *, rank, late, regions):
    args = fn.type.inputs
    pages, stride = ir.MemRefType(args[0]).shape
    extra, pitch = ir.MemRefType(args[1]).shape
    rows, _ = ir.MemRefType(args[7]).shape
    blocks, = ir.MemRefType(args[13]).shape
    if (type(rank) is int and 0 <= rank < 4 and type(late) is bool
            and min(pages, stride, extra, pitch, rows, blocks) > 0):
        problem = CoreProblem(pages, stride, extra, pitch)
        yield (problem, blocks), import_core(problem, rows, blocks, rank, late=late, regions=regions)
