"""TP4 multicast exchange for the Down epilogue."""

from aic.core.codegen.nvgpu.sm100.projection.lowering import DOWN_SLOT_BYTES, DOWN_UNITS
from aic.core.codegen.dtypes import index, int1, int32, int64
from aic.core.codegen.nvgpu.common.intrinsics import bf16x2
from aic.core.dialects import arith, llvm, nvvm
from aic.core.dialects.arith import ICmp
from ..communication.multicast import receive_vector, sanitize


def reduce_down_row(b, problem, lane, row, column, base, total, output, counter, targets, local):
    """Each quad packs one row. Only its leader exchanges the eight BF16 outputs."""
    pair = bf16x2(b, total[1], total[0])
    first = arith.andi(b, lane, 28, index)

    def gather(i):
        source = arith.cast(b, arith.addi(b, first, i, index), int32)
        return nvvm.shfl_sync(b, nvvm.ShflKind.IDX, b.i32(-1), pair, source, b.i32(31))

    words = [gather(i) for i in range(4)]

    def push():
        count = b.ld(counter, int64, alignment=8, ordering=llvm.AtomicOrdering.MONOTONIC,
                     syncscope=llvm.SyncScope.DEVICE)
        epoch = arith.divui(b, count, DOWN_UNITS, int64)
        parity = arith.andi(b, epoch, 1, int64)
        bank = arith.muli(b, parity, problem.world * DOWN_SLOT_BYTES, int64)
        element = arith.addi(b, arith.muli(b, row, problem.outputs, index), base, index)
        offset = arith.cast(b, arith.muli(b, element, 2, index), int64)
        slot = arith.addi(b, bank, offset, int64)
        sent = [sanitize(b, word) for word in words]
        for target in targets:
            b.store_relaxed_sys(b.global_ptr(arith.addi(b, target, slot, int64)), sent)
        receive_vector(b, problem.world, DOWN_SLOT_BYTES, arith.addi(b, local, slot, int64),
                       arith.addi(b, output, offset, int64))

    leader = arith.cmpi(b, ICmp.EQ, column, 0, index)
    valid = arith.cmpi(b, ICmp.ULT, row, problem.rows, index)
    b.if_(arith.andi(b, leader, valid, int1), push)
