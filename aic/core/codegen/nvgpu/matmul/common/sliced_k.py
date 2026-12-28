"""Reduce independent K slices inside one CTA before the fused epilogue."""

from aic.core.codegen.dtypes import WORKGROUP, float32, index, memref_type
from aic.core.dialects import arith, gpu, memref
from aic.core.dialects.arith import ICmp


def scratch_type(slices, registers, threads):
    # Corresponding threads in each slice own the same output registers.
    return memref_type((slices, registers, threads), float32, WORKGROUP)


def reduce_slices(b, acc, scratch, slice_id, tid, slices, registers, writeback):
    """Sum registers in slice order. Only slice zero runs the epilogue."""
    for j in range(registers):
        value = memref.load(b, acc, [b.index(j)])
        memref.store(b, value, scratch, [slice_id, b.index(j), tid])
    gpu.barrier(b)

    def finish():
        for j in range(registers):
            idx = b.index(j)
            value = memref.load(b, acc, [idx])
            for part in range(1, slices):
                other = memref.load(b, scratch, [b.index(part), idx, tid])
                value = arith.addf(b, value, other, float32)
            memref.store(b, value, acc, [idx])
        writeback()

    b.if_(arith.cmpi(b, ICmp.EQ, slice_id, 0, index), finish)
