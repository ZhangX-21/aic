"""Epoch and vector mapping shared by Push and fused combine kernels."""

from aic.core.codegen.dtypes import int32, int64
from aic.core.dialects import arith, nvvm
from aic.core.dialects.arith import ICmp


class PushPlane:
    """The frame of the push protocol in a kernel on (..., P0..P{W-1}, RECV, COUNTER, RANK, SLOT): the thread's vectors (first, stride),
    the block's epoch and the phase offset it selects, the pushes to every workspace, the poll of the own one, the counter flip."""

    def __init__(self, b, workspaces, recv, counter, slot):
        self.b = b
        self.workspaces = workspaces
        self.recv = recv
        self.thread_x = b.read_thread_x()
        block_x = b.read_block_x()
        grid_size_x = b.read_grid_size_x()
        block_size_x = b.read_block_size_x()
        thread_id_high = arith.shrui(b, self.thread_x, 5, int32)
        nbl_offset = arith.muli(b, thread_id_high, grid_size_x, int32)
        first_base = arith.addi(b, nbl_offset, block_x, int32)
        thread_id_offset = arith.muli(b, first_base, 32, int32)
        thread_id_masked = arith.andi(b, self.thread_x, 31, int32)
        self.first = arith.addi(b, thread_id_offset, thread_id_masked, int32)
        self.stride = arith.muli(b, block_size_x, grid_size_x, int32)
        self.counter = b.gep(counter, self.wide(block_x, 4))
        self.epoch = b.ld(self.counter, int32, alignment=4)
        epoch_masked = arith.andi(b, self.epoch, 1, int32)
        self.phase = arith.muli(b, self.wide(epoch_masked, len(workspaces)), slot, int64)

    def wide(self, x, scale=1):
        """the i32 x as an i64, times scale"""
        x = arith.cast(self.b, x, int64)
        return x if scale == 1 else arith.muli(self.b, x, scale, int64)

    def finish(self):
        """the block barrier, then thread 0 flips the block's counter"""
        b = self.b
        nvvm.barrier(b)

        def emit_st():
            epoch_xor = arith.xori(b, self.epoch, 1, int32)
            return b.st(epoch_xor, self.counter, int32, alignment=4)

        b.if_(arith.cmpi(b, ICmp.EQ, self.thread_x, 0, int32), emit_st)
