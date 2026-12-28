"""FP8 cp.async pipeline for a single Blackwell CTA."""
from aic.core.codegen.dtypes import GLOBAL_PTR, SHARED_PTR, float32, index, int1, int32, int32x4, int64
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.nvgpu.common.memory import byte_offset
from aic.core.codegen.nvgpu.sm100 import tcgen05_gemm_ops as tc
from aic.core.dialects import arith, gpu, llvm, nvvm, vector
from aic.core.dialects.arith import ICmp

from ..common.fp8 import validate_fp8_tile
from .storage import single_storage


def gen_fp8_gemm_sm100(M, N, K, BN=256, stages=4, name="tc100_gemm", scaled=False):
    validate_fp8_tile(1, stages, (128, BN, 128), (M, N, K), scaled)
    scratch, smem = single_storage(BN, stages)
    bm, bk, threads = 128, 128, 256
    count = K // bk
    stride = (bm + BN) * bk
    b = KernelBuilder([GLOBAL_PTR] * (5 if scaled else 3))
    sm = b.smem_base(smem, alignment=tc.SWIZZLED_TILE_ALIGNMENT)
    bars = arith.addi(b, sm, scratch, index)
    slot = tc.mbarrier_ptr(b, bars, stages + 1)
    group = nvvm.CTAGroup.CTA_1
    thread = b.read_thread_x()
    leader = arith.cmpi(b, ICmp.EQ, thread, 0, int32)
    alloc = arith.cmpi(b, ICmp.ULT, thread, 32, int32)
    m = arith.muli(b, b.read_block_y(), bm, int32)
    n = arith.muli(b, b.read_block_x(), BN, int32)
    chunk = arith.andi(b, thread, 7, int32)
    row = arith.shrui(b, thread, 3, int32)
    swizzle = arith.xori(b, chunk, arith.andi(b, row, 7, int32), int32)
    within = arith.addi(b, arith.muli(b, row, bk, int32), arith.muli(b, swizzle, 16, int32), int32)

    def source(ptr, start):
        r = arith.addi(b, start, row, int32)
        return b.gep(ptr, arith.addi(b, byte_offset(b, r, K), byte_offset(b, chunk, 16), int64))

    left = source(b.args[0], m)
    right = source(b.args[1], n)

    def stage_base(stage):
        return arith.addi(b, sm, arith.muli(b, stage, stride, index), index)

    def load(stage, k):
        base = arith.addi(b, stage_base(stage), arith.cast(b, within, index), index)
        off = byte_offset(b, k, bk)
        for src, rows, delta in ((left, bm, 0), (right, BN, bm * bk)):
            for j in range(rows // 32):
                dst = b.shared_index(arith.addi(b, base, delta + j * 32 * bk, index))
                ptr = b.gep(src, arith.addi(b, off, j * 32 * K, int64))
                nvvm.cp_async_shared_global(b, dst, ptr, 16, nvvm.LoadCacheModifierKind.CG)

    if scaled:
        nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)
    for i in range(stages - 1):
        if i < count:
            load(b.index(i), b.index(i))
        nvvm.cp_async_commit_group(b)

    b.if_(alloc, lambda: tc.allocate_tmem(b, slot, BN, group))
    b.if_(leader, lambda: tc.init_gemm_barriers(b, bars, stages + 1))
    tc.sync_tmem_allocation(b)
    tmem = llvm.load(b, slot, int32, SHARED_PTR, alignment=4)
    descriptor = tc.mma_f32_descriptor(bm, BN, tf32=False)

    def barrier(stage):
        return b.shared_index(arith.addi(b, bars, arith.muli(b, stage, 8, index), index))

    def step(k):
        stage = arith.remui(b, k, stages, index)
        nvvm.cp_async_wait_group(b, stages - 2)
        nvvm.fence_proxy(b, nvvm.ProxyKind.ASYNC_SHARED, space=nvvm.SharedSpace.SHARED_CTA)
        gpu.barrier(b)

        def issue():
            nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC)
            dest = tc.tmem_ptr_from_column(b, tmem)
            address = arith.cast(b, stage_base(stage), int64)
            units = arith.shrui(b, arith.andi(b, address, 0x3FFFF, int64), 4, int64)
            base = arith.ori(b, units, tc.K_MAJOR_LAYOUT, int64)
            for j in range(bk // 32):
                a = arith.addi(b, base, j * 2, int64)
                w = arith.addi(b, a, bm * bk // 16, int64)
                use_acc = b.const(1, int1) if j else arith.cmpi(b, ICmp.NE, k, 0, index)
                nvvm.tcgen05_mma(b, dest, a, w, b.i32(descriptor), use_acc, nvvm.Tcgen05MMAKind.F8F6F4, group)
            nvvm.tcgen05_commit(b, barrier(stage), group=group)

        b.if_(leader, issue)
        future = arith.addi(b, k, stages - 1, index)

        def refill():
            def wait_previous():
                prev = arith.subi(b, k, 1, index)
                parity = arith.andi(b, arith.divui(b, prev, stages, index), 1, index)
                b.wait_parity(barrier(arith.remui(b, prev, stages, index)), arith.cast(b, parity, int32))

            b.if_(arith.cmpi(b, ICmp.UGT, k, 0, index), wait_previous)
            load(arith.remui(b, future, stages, index), future)

        b.if_(arith.cmpi(b, ICmp.ULT, future, count, index), refill)
        nvvm.cp_async_commit_group(b)

    b.for_(b.index(0), b.index(count), b.index(1), step)
    if scaled:
        nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)
    last = count - 1
    b.wait_parity(tc.mbarrier_ptr(b, bars, last % stages), b.i32((last // stages) & 1))
    nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC)

    def output():
        warp_row = arith.andi(b, thread, -32, int32)
        base = arith.addi(b, tmem, arith.shli(b, warp_row, 16, int32), int32)
        r = arith.addi(b, m, thread, int32)
        ptr = b.gep(b.args[2], arith.addi(b, byte_offset(b, r, N * 2), byte_offset(b, n, 2), int64))
        scale = None
        if scaled == "tensor":
            scale = arith.mulf(b, b.ld(b.args[3], float32, alignment=4, invariant=True), b.ld(b.args[4], float32, alignment=4, invariant=True))
        elif scaled == "row":
            scale = b.ld(b.gep(b.args[3], byte_offset(b, r, 4)), float32, alignment=4, invariant=True)
            scales = b.gep(b.args[4], byte_offset(b, n, 4))
        for col in range(0, BN, 32):
            chunk, = tc.load_accumulator_chunks(b, base, col)
            values = tc.accumulator_words(b, chunk)
            for j in range(0, 32, 8):
                columns = []
                if scaled == "row":
                    for h in (0, 4):
                        vec = b.ld(scales, int32x4, offset=(col + j + h) * 4, alignment=16, invariant=True)
                        columns.extend(vector.extract(b, vec, [u], int32x4, int32) for u in range(4))
                words = tc.pack_bf16_accumulators(b, values[j:j + 8], scale, columns)
                b.st(vector.from_elements(b, words, int32x4), ptr, int32x4, offset=(col + j) * 2, alignment=16)

    b.if_(arith.cmpi(b, ICmp.ULT, thread, bm, int32), output)
    nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.BEFORE_THREAD_SYNC)
    gpu.barrier(b)
    b.if_(alloc, lambda: tc.deallocate_tmem(b, tmem, BN, group))
    return name, b.func(name), (N // BN, M // bm, 1), (threads, 1, 1), smem
