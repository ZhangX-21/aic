"""SM100 one-shot collective with device-side bank selection."""

from aic.core.codegen.dtypes import GLOBAL_PTR, index, int32x4, int64
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from .multicast import increment_counter, receive_vector, sanitize
from aic.core.codegen.packing import words
from aic.core.dialects import arith, gpu, llvm, nvvm
from aic.core.dialects.arith import ICmp
from aic.core.codegen.nvgpu.sm100.communication.lowering import BLOCK, OneShotPlan


def emit_oneshot(plan: OneShotPlan):
    name = "oneshot_ar"
    world, nvec = plan.problem.world, plan.vectors
    grid, slot_bytes = plan.grid, plan.slot_bytes
    b = KernelBuilder([GLOBAL_PTR] * 3 + [int64] * (world + 1))
    X, O, CTR, *targets, UC = b.args
    thread_x = b.thread_x_index()
    block_x = b.block_x_index()
    x64 = b.ptr_to_i64(X)
    o64 = b.ptr_to_i64(O)
    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)
    cnt = b.ld(CTR, int64, alignment=8, ordering=llvm.AtomicOrdering.MONOTONIC, syncscope=llvm.SyncScope.DEVICE)
    cnt_div_grid = arith.divui(b, cnt, grid, int64)
    par64 = arith.andi(b, cnt_div_grid, 1, int64)
    block_x_offset = arith.muli(b, block_x, BLOCK, index)
    v = arith.addi(b, block_x_offset, thread_x, index)

    def push_and_reduce():
        voff = arith.muli(b, arith.cast(b, v, int64), 16, int64)
        par_off = arith.muli(b, par64, world * slot_bytes, int64)                       # parity * world slots
        offset = arith.addi(b, par_off, voff, int64)
        uc_base = arith.addi(b, UC, par_off, int64)
        uc = arith.addi(b, uc_base, voff, int64)                      # local slot of source 0, vector v
        x_addr = arith.addi(b, x64, voff, int64)
        o_addr = arith.addi(b, o64, voff, int64)
        x_addr_ptr = b.global_ptr(x_addr)
        x_addr_value = b.ld(x_addr_ptr, int32x4, alignment=16)
        data = [sanitize(b, x) for x in words(b, x_addr_value)]
        for target in targets:
            b.store_relaxed_sys(b.global_ptr(arith.addi(b, target, offset, int64)), data)
        receive_vector(b, world, slot_bytes, uc, o_addr)

    b.if_(arith.cmpi(b, ICmp.ULT, v, nvec, index), push_and_reduce)
    gpu.barrier(b)
    # every thread of this CTA has read the count before it is added to (a multiple of grid is reached only by the last CTA)
    b.if_(arith.cmpi(b, ICmp.EQ, thread_x, 0, index), lambda: increment_counter(b, CTR))
    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)
    text = b.func(name)
    return name, text, (grid, 1, 1), (BLOCK, 1, 1)
