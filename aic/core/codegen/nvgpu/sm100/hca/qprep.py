"""HCA query preparation for one token with a device-side position lookup."""
from aic.core.codegen.dtypes import GLOBAL_PTR, int32, int32x4, int64
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.nvgpu.sm100.hca.core import qprep
from aic.core.dialects import arith, vector


def emit_qprep(plan, name="hca_qprep"):
    b = KernelBuilder([GLOBAL_PTR] * 4)
    query, table, position, output = b.args
    # Bind the logical [1, rotary] input without reading position on the host.
    pos = b.ld(position, int64, alignment=8)
    row = b.gep(table, arith.muli(b, pos, plan.problem.rotary * 4, int64))
    thread = b.read_thread_x()
    if plan.grid[0] > 1:
        offset = arith.muli(b, b.read_block_x(), plan.block[0], int32)
        thread = arith.addi(b, offset, thread, int32)
    values, start = qprep(b, query, row, thread, plan.problem.eps)
    dest = b.gep(output, start)
    for r in range(plan.words_per_lane // 4):
        words = vector.from_elements(b, values[4 * r:4 * r + 4], int32x4)
        b.st(words, dest, int32x4, offset=plan.chunk_stride * r, alignment=16)
    return name, b.func(name, max_threads=plan.block[0])
