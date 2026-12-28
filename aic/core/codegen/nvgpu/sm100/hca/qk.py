"""One CTA computes KV @ Q.T and writes the dense FP32 score tile."""
from aic.core.codegen.dtypes import GLOBAL_PTR, SHARED_PTR, int32, int32x4, int64, vector as vector_type
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.nvgpu.common.memory import byte_offset
from aic.core.codegen.nvgpu.sm100.attention import (
    DESC_HI, alloc_tmem, free_tmem, load_scores, score_mmas, smem_desc, sync_slot,
)
from aic.core.codegen.nvgpu.sm100.tcgen05_gemm_ops import tile_base
from aic.core.dialects import arith, nvvm, vector
from aic.core.dialects.arith import ICmp


def gen_qk_kernel(plan, name="hca_qk"):
    BT, H, D = plan.problem.keys, plan.problem.heads, plan.problem.width
    smem = plan.shared_bytes
    b = KernelBuilder([GLOBAL_PTR] * 3)
    KV, Q, OUT = b.args
    i32 = b.i32

    thread_x = b.read_thread_x()
    base = tile_base(b, smem)

    def sh(offset):
        return b.gep(base, offset, int32, pointer_type=SHARED_PTR)

    row = arith.shrui(b, thread_x, 3, int32)
    chunk = arith.andi(b, thread_x, 7, int32)
    column = arith.xori(b, arith.andi(b, row, 7, int32), chunk, int32)
    shared = arith.addi(b, arith.muli(b, row, 128, int32), arith.muli(b, column, 16, int32), int32)
    source = arith.addi(b, byte_offset(b, row, D * 2), byte_offset(b, chunk, 16), int64)

    # Eight lanes cover a 128-byte row in each swizzled atom.
    for src, rows, start in ((KV, BT, 0), (Q, H, plan.query_offset)):
        for group in range(0, rows, 16):
            for atom in range(plan.atoms):
                offset = group * D * 2 + atom * 128
                target = start + (atom * rows + group) * 128
                ptr = b.gep(src, arith.addi(b, source, b.i64(offset), int64))
                dest = sh(arith.addi(b, shared, target, int32))
                nvvm.cp_async_shared_global(b, dest, ptr, 16, nvvm.LoadCacheModifierKind.CG)
            nvvm.cp_async_commit_group(b)
    bar = sh(plan.barrier_offset)
    slot = sh(plan.barrier_offset + 16)
    alloc_tmem(b, slot, bar, thread_x, 32)
    nvvm.cp_async_wait_group(b, 0)
    nvvm.fence_proxy(b, nvvm.ProxyKind.ASYNC_SHARED, space=nvvm.SharedSpace.SHARED_CTA)
    tmem = sync_slot(b, slot)
    da = smem_desc(b, base, 0, DESC_HI)
    db = smem_desc(b, base, plan.query_offset, DESC_HI)
    b.if_(arith.cmpi(b, ICmp.EQ, thread_x, 0, int32), lambda: score_mmas(b, tmem, da, db, plan.atoms, H, bar))
    b.wait_parity(bar, i32(0))
    nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC)
    warp = arith.shrui(b, thread_x, 5, int32)
    raw, _ = load_scores(b, tmem, warp)
    # Each half warp writes eight columns for the same sixteen rows.
    lane_row = arith.andi(b, thread_x, 15, int32)
    row = arith.addi(b, arith.shli(b, warp, 4, int32), lane_row, int32)
    half = arith.andi(b, thread_x, 16, int32)
    col = arith.shrui(b, half, 1, int32)
    index = arith.addi(b, arith.muli(b, row, H, int32), col, int32)
    output_offset = byte_offset(b, index, 4)
    oa = b.gep(OUT, output_offset)
    for k in range(2):
        v4_vec = vector.from_elements(b, [vector.extract(b, raw, [4 * k + j], vector_type(8, int32), int32) for j in range(4)], int32x4)
        b.st(v4_vec, oa, int32x4, offset=16 * k, alignment=16)
    free_tmem(b, thread_x, tmem, 32)
    return name, b.func(name, max_threads=plan.threads)
