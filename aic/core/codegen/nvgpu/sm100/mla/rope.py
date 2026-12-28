"""Rotate the strided Q and K suffixes in place."""
from aic.core.codegen.dtypes import GLOBAL_PTR, int32, int64
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.nvgpu.common.memory import byte_offset
from aic.core.codegen.nvgpu.sm100.mla.fusion import rotate_in_place
from aic.core.dialects import arith, nvvm
from aic.core.dialects.arith import ICmp


def emit_rope64(plan):
    p = plan.problem
    b = KernelBuilder([GLOBAL_PTR] * 4)
    query, key, table, positions = b.args
    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)
    tid = b.read_thread_x()
    base = arith.muli(b, b.read_block_x(), plan.block[0], int32)
    worker = arith.shrui(b, arith.addi(b, base, tid, int32), 3, int32)
    heads = p.QH + p.KH

    def work():
        token = arith.divui(b, worker, heads, int32)
        head = arith.remui(b, worker, heads, int32)
        pos = b.ld(b.gep(positions, byte_offset(b, token, 8)), int64, alignment=8)
        lane = byte_offset(b, arith.andi(b, tid, 7, int32), 16)
        is_key = arith.cmpi(b, ICmp.EQ, head, p.QH, int32)
        qrow = b.gep(query, byte_offset(b, token, p.QS * 2))
        qptr = b.gep(qrow, byte_offset(b, head, p.QHS * 2))
        kptr = b.gep(key, byte_offset(b, token, p.KS * 2))
        ptr = b.gep(arith.select(b, is_key, kptr, qptr, GLOBAL_PTR), lane)
        rotate_in_place(b, ptr, table, pos, lane)

    b.if_(arith.cmpi(b, ICmp.ULT, worker, p.M * heads, int32), work)
    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)
    return b.func("mla_rope64", max_threads=plan.block[0])
