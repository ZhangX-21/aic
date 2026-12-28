"""Verify all SSA users, tile effects and ordered destinations before lowering."""
from mlir import ir

from aic.core.semantics import module_contract
from aic.problems.hca.core import CoreProblem, DEFAULT_LAYOUT, FLASH_LAYOUT
from aic.importer.hca.partial import import_partial


@module_contract
def match_partial(fn, mode, *, regions):
    args = fn.type.inputs
    pages, stride = ir.MemRefType(args[0]).shape
    extra, extra_stride = ir.MemRefType(args[1]).shape
    rows, _ = ir.MemRefType(args[7]).shape
    capacity = ir.MemRefType(args[3]).shape[1]
    layout = FLASH_LAYOUT if capacity == FLASH_LAYOUT[2] else DEFAULT_LAYOUT
    p = CoreProblem(pages, stride, extra, extra_stride, layout)
    if min(pages, stride, extra, extra_stride, rows) > 0 and mode in (0, 1, 2):
        yield p, import_partial(p, mode, rows, regions=regions)
