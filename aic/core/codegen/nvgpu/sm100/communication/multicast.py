"""Multicast exchange primitives for OneShot and Down."""

from aic.core.codegen.dtypes import GLOBAL_PTR, float32, int1, int32, int64
from aic.core.codegen.nvgpu.common.intrinsics import bf16x2
from aic.core.codegen.packing import bf16_halves
from aic.core.dialects import arith, llvm
from aic.core.dialects.arith import ICmp


def sanitize(b, word):
    """Zero denotes an empty slot. Encode a pair of zeros with one negative zero."""
    return arith.select(b, arith.cmpi(b, ICmp.EQ, word, 0, int32), b.i32(0x8000), word, int32)


def increment_counter(b, ptr):
    llvm.atomicrmw(b, llvm.AtomicBinOp.ADD, ptr, b.i64(1), llvm.AtomicOrdering.RELEASE, int64, GLOBAL_PTR,
                   syncscope=llvm.SyncScope.DEVICE, alignment=8)


def receive_vector(b, world, slot_bytes, uc, out):
    """Poll each payload word itself, then retire the complete vector."""
    base = b.global_ptr(uc)
    slots = [b.gep(base, rank * slot_bytes) for rank in range(world)]

    def poll():
        values = [word for slot in slots for word in b.load_relaxed_sys(slot)]
        ready = arith.all_of(b, [arith.cmpi(b, ICmp.NE, word, 0, int32) for word in values])
        return arith.xori(b, ready, b.const(1, int1), int1), *values

    received = b.while_(poll, lambda *args: (), result_types=[int32] * (4 * world))
    for slot in slots:
        b.store_relaxed_sys(slot, [b.i32(0)] * 4)
    result = []
    for i in range(4):
        lo, hi = bf16_halves(b, received[i])
        for word in received[i + 4::4]:
            x, y = bf16_halves(b, word)
            lo = arith.addf(b, lo, x, float32)
            hi = arith.addf(b, hi, y, float32)
        result.append(bf16x2(b, hi, lo))
    b.store_words(out, result)
