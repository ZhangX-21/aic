"""Indexer WK. Sum the four split-K contributions in cuBLAS order."""
from aic.core.codegen.dtypes import (
    CLUSTER_PTR, F32X4_STRUCT, GLOBAL_PTR, I32X4_STRUCT, SHARED_PTR,
    bfloat16, float32, float32x4, int32, int64,
)
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.nvgpu.common.memory import byte_offset
from aic.core.dialects import arith, llvm, nvvm, vector
from aic.core.dialects.arith import ICmp


def gen_wk_kernel(plan, name="mla_wk"):
    p = plan.problem
    b = KernelBuilder([GLOBAL_PTR] * 3)
    x, w, out = b.args
    sm = b.smem_ptr(plan.smem)
    lane = b.read_thread_x()
    block = b.read_block_x()
    rank = arith.andi(b, block, 3, int32)
    tile = arith.shrui(b, block, 2, int32)
    group = arith.shrui(b, lane, 2, int32)
    pair = arith.andi(b, lane, 3, int32)

    def offset(*terms):
        total = b.i64(0)
        for index, stride in terms:
            total = arith.addi(b, total, byte_offset(b, index, stride), int64)
        return total

    def shared(ptr, index):
        return b.gep(ptr, index, pointer_type=SHARED_PTR)

    # Each lane moves four 16-byte vectors per 16 x 64 panel.
    row = arith.shrui(b, lane, 3, int32)
    col = arith.andi(b, lane, 7, int32)
    weight_stride = p.k * 2
    src = b.gep(w, offset((tile, 16 * weight_stride), (rank, plan.split_bytes), (row, weight_stride), (col, 16)))
    dst = shared(sm, offset((row, 144), (col, 16)))
    batch = plan.panels_per_group
    panel_bytes = 16 * 144

    def issue(start):
        for panel in range(start, start + batch):
            for i in range(4):
                to = shared(dst, panel % plan.stages * panel_bytes + i * 4 * 144)
                fr = b.gep(src, panel * 128 + i * 4 * weight_stride)
                nvvm.cp_async_shared_global(b, to, fr, 16, nvvm.LoadCacheModifierKind.CG)
        nvvm.cp_async_commit_group(b)

    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)
    # Padded MMA columns never reach a store. Reuse row zero for their
    # fragments so every lane has a valid address even on a strided input.
    valid = arith.cmpi(b, ICmp.ULT, group, p.m, int32)
    token_row = arith.select(b, valid, group, b.i32(0), int32)
    xp = b.gep(x, offset((rank, plan.split_bytes), (token_row, p.stride * 2), (pair, 4)))
    inputs = [[b.ld(xp, int32, offset=k * 32 + d, alignment=4) for d in (0, 16)]
              for k in range(plan.panels * 4)]
    for start in range(0, plan.stages, batch):
        issue(start)
    # ldmatrix.x4 reads the two 8-row halves before advancing K.
    half = arith.andi(b, lane, 15, int32)
    side = arith.shrui(b, lane, 4, int32)
    base = shared(sm, offset((half, 144), (side, 16)))
    acc = [b.f32(0.0)] * 4
    for start in range(0, plan.panels, batch):
        nvvm.cp_async_wait_group(b, min(7, (plan.panels - start) // batch - 1))
        nvvm.barrier(b)
        for k in range(start * 4, (start + batch) * 4):
            ptr = shared(base, k // 4 % plan.stages * panel_bytes + k % 4 * 32)
            frag = nvvm.ldmatrix(b, ptr, 4, nvvm.MMALayout.ROW, (8, 8), nvvm.LdStMatrixEltType.B16, I32X4_STRUCT)
            a = [llvm.extractvalue(b, frag, [i], I32X4_STRUCT) for i in range(4)]
            result = nvvm.mma_sync(b, a, inputs[k], acc, int32, int32, float32, F32X4_STRUCT,
                                   (16, 8, 16), nvvm.MMALayout.ROW, nvvm.MMALayout.COL,
                                   a_ptx_type=nvvm.MMATypes.BF16, b_ptx_type=nvvm.MMATypes.BF16)
            acc = [llvm.extractvalue(b, result, [i], F32X4_STRUCT) for i in range(4)]
        if start + plan.stages < plan.panels:
            nvvm.barrier(b)
            issue(start + plan.stages)

    slot = shared(shared(sm, plan.smem - 512), byte_offset(b, lane, 16))
    llvm.store(b, vector.from_elements(b, acc, float32x4), slot, float32x4, SHARED_PTR, alignment=16)
    nvvm.cluster_arrive(b, aligned=True)
    nvvm.cluster_wait(b, aligned=True)

    def reduce_splits():
        total = vector.from_elements(b, acc, float32x4)
        for peer in range(1, plan.cluster[0]):
            remote = nvvm.mapa(b, slot, b.i32(peer))
            partial = llvm.load(b, remote, float32x4, CLUSTER_PTR, alignment=16)
            total = arith.addf(b, total, partial, float32x4)
        for i in range(2):
            token = arith.addi(b, arith.shli(b, pair, 1, int32), i, int32)
            dest = b.gep(out, offset((token, p.n * 2), (tile, 32), (group, 2)))

            def write(i=i, dest=dest):
                for j in range(2):
                    value = vector.extract(b, total, [i + j * 2], float32x4, float32)
                    b.st(arith.truncf(b, value, float32, bfloat16), dest, bfloat16, offset=j * 16, alignment=2)

            b.if_(arith.cmpi(b, ICmp.ULT, token, p.m, int32), write)

    b.if_(arith.cmpi(b, ICmp.EQ, rank, 0, int32), reduce_splits)
    # Keep peer shared memory alive until rank zero has finished all loads.
    nvvm.cluster_arrive(b, aligned=True)
    nvvm.cluster_wait(b, aligned=True)
    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)
    return name, b.func(name, max_threads=plan.block[0], cluster=plan.cluster)
