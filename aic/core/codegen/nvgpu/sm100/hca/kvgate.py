"""Pair warps by K or by token rows to match cuBLAS FP32 accumulation."""
from aic.core.codegen.dtypes import (
    F32X4_STRUCT, I32X4_STRUCT, llvm_struct, GENERIC_PTR, GLOBAL_PTR, SHARED_PTR, float32, float32x4, int1, int32,
    int32x4, int64,
)
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.nvgpu.common.memory import byte_offset
from aic.core.codegen.nvgpu.sm100.tcgen05_gemm_ops import tile_base
from aic.core.dialects import arith, llvm, nvvm, vector
from aic.core.dialects.arith import ICmp
from aic.problems.hca.kvgate import KvGateProblem
from aic.core.codegen.nvgpu.sm100.hca.input_lowering import gate_layout

TMAP = GENERIC_PTR               # the tensor map argument (by value in parameter space, see tensor_map_param)


def smem_kvgate_ms(K, T, CB, WPC=1):
    return gate_layout(KvGateProblem(T, 1024, K, K), CB, WPC).shared


def gen_kvgate_ms_kernel(cfg, name="hca_kvgate_ms"):
    p = KvGateProblem(cfg["T"], cfg["N"], cfg["K"], cfg["XS"])
    return emit_gate(gate_layout(p, cfg.get("CB", 16), cfg.get("WPC", 1)), name)


def emit_gate(plan, name="hca_kvgate_ms"):
    p = plan.problem
    N, T, XS = p.n, p.t, p.stride
    CB, WPC = plan.box, plan.warps
    NT, NB = plan.token_tiles, plan.chunks
    KH, NBOX = NB * 64, NB // CB
    XOFF, BOFF = plan.x_offset, plan.barrier_offset
    b = KernelBuilder([GLOBAL_PTR] * 5 + [TMAP])
    W_, X, OUT, WS, CNT, TM = b.args
    i32 = b.i32
    thread_x = b.read_thread_x()
    wid = arith.shrui(b, thread_x, 5, int32)
    lane = arith.andi(b, thread_x, 31, int32)
    region = tile_base(b, plan.shared)
    wid_offset = arith.muli(b, wid, i32(plan.warp_bytes), int32)
    base = b.gep(region, wid_offset, int32, pointer_type=SHARED_PTR)
    sh = lambda offset: b.gep(base, offset, int32, pointer_type=SHARED_PTR)
    block_x = b.read_block_x()
    block_x_offset = arith.muli(b, block_x, WPC, int32)
    pid = arith.addi(b, block_x_offset, wid, int32)
    leader = arith.cmpi(b, ICmp.EQ, lane, 0, int32)
    rb = arith.shrui(b, pid, 1, int32)
    sp = arith.andi(b, pid, 1, int32)
    g = arith.shrui(b, lane, 2, int32)
    q = arith.andi(b, lane, 3, int32)
    l4 = arith.shrui(b, lane, 3, int32)
    c16 = arith.andi(b, lane, 7, int32)
    row0 = arith.shli(b, rb, 4, int32)
    # Non-split rows use X as the 16-row MMA operand, so each warp
    # reads eight weight rows exactly once across the full reduction.
    weight_bytes = 2048 if plan.split else 1024
    if not plan.split:
        row0 = arith.shli(b, pid, 3, int32)
    ch0 = arith.muli(b, sp, NB, int32) if plan.split else i32(0)

    def weights():                     # lane 0: the barriers and all TMAs of the half's weight
        for i in range(NBOX):
            value_ptr = sh(BOFF + 8 * i)
            nvvm.mbarrier_init(b, value_ptr, i32(1))
        nvvm.fence_mbarrier_init(b)
        for i in range(NBOX):
            value_ptr = sh(BOFF + 8 * i)
            nvvm.mbarrier_arrive_expect_tx(b, value_ptr, i32(CB * weight_bytes))
            value_ptr = sh(i * CB * weight_bytes)
            value_ptr_2 = sh(BOFF + 8 * i)
            zero_const = i32(0)
            ch0_index = arith.addi(b, ch0, i * CB, int32)
            nvvm.cp_async_bulk_tensor_shared_cluster_global(b, value_ptr, TM, value_ptr_2, [zero_const, row0, ch0_index], cta_only=True, dst_type=SHARED_PTR)
    b.if_(leader, weights)
    # x rows of this lane's chunk group l4, its 16 byte chunk c16 at chunk ^ (row % 8)

    def compute_swizzled(r):
        c16_xor = arith.xori(b, c16, r, int32)
        return arith.shli(b, c16_xor, 4, int32)

    swizzled = [compute_swizzled(r) for r in range(8)]
    l4_offset = arith.muli(b, l4, NT * 1024, int32)
    xrows = arith.addi(b, l4_offset, XOFF, int32)
    zero4 = vector.from_elements(b, [i32(0)] * 4, int32x4)
    for i in range(0, NB, 4):
        for r in range(T, 8 * NT):
            xrows_index = arith.addi(b, xrows, swizzled[r & 7], int32)
            xrows_index_2 = arith.addi(b, xrows_index, i * NT * 1024 + r * 128, int32)
            xrows_ptr = sh(xrows_index_2)
            b.st(zero4, xrows_ptr, int32x4, alignment=16, pointer_type=SHARED_PTR)
    nvvm.bar_warp_sync(b, i32(-1))
    # Only the immutable projection weights are independent of the producer.
    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)
    # x: piece lane + 32 j of each row's half (16 bytes): chunk l4 + 4 j, 16 byte column c16
    lane_i64 = byte_offset(b, lane, 16)
    sp_i64 = byte_offset(b, sp, KH * 2 if plan.split else 0)
    xg_base = arith.addi(b, lane_i64, sp_i64, int64)
    xg = b.gep(X, xg_base)
    for r in range(T):
        source = b.gep(xg, r * XS * 2)
        row = arith.addi(b, xrows, swizzled[r & 7], int32)
        for j in range(NB // 4):
            row_index = arith.addi(b, row, j * 4 * NT * 1024 + r * 128, int32)
            row_ptr = sh(row_index)
            xg_ptr = b.gep(source, j * 512)
            nvvm.cp_async_shared_global(b, row_ptr, xg_ptr, 16, nvvm.LoadCacheModifierKind.CG)
    nvvm.cp_async_commit_group(b)
    nvvm.cp_async_wait_group(b, 0)
    nvvm.bar_warp_sync(b, i32(-1))
    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)
    # A supplies 16 rows and B supplies 8. Each group of eight lanes
    # addresses one 8x8 BF16 fragment in the 128-byte swizzled layout.
    def fragment_base(rows, k):
        row = arith.andi(b, lane, rows - 1, int32)
        side = arith.andi(b, arith.shrui(b, lane, 4 if rows == 16 else 3, int32), 1, int32)
        column = arith.xori(b, c16, arith.addi(b, side, 2 * k, int32), int32)
        return arith.addi(b, arith.muli(b, row, 128, int32), arith.muli(b, column, 16, int32), int32)

    a_base = [fragment_base(16, k) for k in range(4)]
    b_base = [fragment_base(8, k) for k in range(4)]

    def matrix(index, offset, count):
        ptr = sh(arith.addi(b, index, offset, int32))
        ty = I32X4_STRUCT if count == 4 else llvm_struct(int32, count=2)
        values = nvvm.ldmatrix(b, ptr, count, nvvm.MMALayout.ROW, (8, 8), nvvm.LdStMatrixEltType.B16, ty)
        return [llvm.extractvalue(b, values, [k], ty) for k in range(count)]

    acc = [[b.f32(0.0)] * 4 for _ in range(NT if plan.split else 1)]
    for i in range(NB):
        if i % CB == 0:
            value_ptr = sh(BOFF + 8 * (i // CB))
            b.wait_parity(value_ptr, i32(0))
            nvvm.bar_warp_sync(b, i32(-1))
        for kk in range(4):
            a = matrix(a_base[kk], (0 if plan.split else XOFF) + i * 2048, 4)
            for n in range(len(acc)):
                o = XOFF + i * NT * 1024 + n * 1024 if plan.split else i * 1024
                rhs = matrix(b_base[kk], o, 2)
                d = nvvm.mma_sync(b, a, rhs, acc[n], int32, int32, float32, F32X4_STRUCT, (16, 8, 16),
                                  nvvm.MMALayout.ROW, nvvm.MMALayout.COL, a_ptx_type=nvvm.MMATypes.BF16, b_ptx_type=nvvm.MMATypes.BF16)
                acc[n] = [llvm.extractvalue(b, d, [k], F32X4_STRUCT) for k in range(4)]

    if not plan.split:
        col = arith.addi(b, row0, arith.shli(b, q, 1, int32), int32)
        for j, value in enumerate(acc[0]):
            row = arith.addi(b, g, (j >> 1) * 8, int32)
            index = arith.addi(b, arith.muli(b, row, N, int32), col, int32)
            ptr = b.gep(OUT, byte_offset(b, arith.addi(b, index, j & 1, int32), 4))
            b.st_if(arith.cmpi(b, ICmp.ULT, row, T, int32), value, ptr)
        return name, b.func(name, max_threads=32 * WPC)

    pid_offset = arith.muli(b, pid, 32 * NT, int32)
    mine_base = arith.addi(b, pid_offset, lane, int32)
    pid_i64 = byte_offset(b, mine_base, 16)
    mine = b.gep(WS, pid_i64)
    pid_xor = arith.xori(b, pid, 1, int32)
    pid_offset = arith.muli(b, pid_xor, 32 * NT, int32)
    other_base = arith.addi(b, pid_offset, lane, int32)
    pid_i64 = byte_offset(b, other_base, 16)
    other = b.gep(WS, pid_i64)
    for n in range(NT):
        acc_vec = vector.from_elements(b, acc[n], float32x4)
        b.st(acc_vec, mine, float32x4, offset=n * 512, alignment=16)
    llvm.fence(b, llvm.AtomicOrdering.ACQ_REL, llvm.SyncScope.DEVICE)
    nvvm.bar_warp_sync(b, i32(-1))

    def compute_ticket():
        rb_i64 = byte_offset(b, rb, 4)
        cnt_ptr = b.gep(CNT, rb_i64)
        return (llvm.atomicrmw(b, llvm.AtomicBinOp.ADD, cnt_ptr, i32(1), llvm.AtomicOrdering.MONOTONIC, int32, GLOBAL_PTR,
                               syncscope=llvm.SyncScope.DEVICE),)

    ticket = b.if_(leader, compute_ticket, lambda: (i32(0),), [int32])
    ticket = nvvm.shfl_sync(b, nvvm.ShflKind.IDX, i32(-1), ticket, i32(0), i32(31), int32)

    def merge():
        llvm.fence(b, llvm.AtomicOrdering.ACQ_REL, llvm.SyncScope.DEVICE)
        tok0 = arith.shli(b, q, 1, int32)
        tok0_offset = arith.muli(b, tok0, N, int32)
        rb_scaled = arith.shli(b, rb, 4, int32)
        oa_base = arith.addi(b, rb_scaled, g, int32)
        oa_base_2 = arith.addi(b, tok0_offset, oa_base, int32)
        tok0_i64 = byte_offset(b, oa_base_2, 4)
        oa = b.gep(OUT, tok0_i64)
        for n in range(NT):
            true_flag = b.const(1, int1)
            other_ptr = b.gep(other, n * 512)
            theirs = b.ld_if(true_flag, other_ptr, float32, count=4, cache=nvvm.LoadCacheModifierKind.CG)
            for j in range(4):
                v = arith.addf(b, acc[n][j], theirs[j], float32)
                tok0_index = arith.addi(b, tok0, n * 8 + (j & 1), int32)
                ok = arith.cmpi(b, ICmp.ULT, tok0_index, T, int32)
                oa_ptr = b.gep(oa, ((n * 8 + (j & 1)) * N + (j >> 1) * 8) * 4)
                b.st_if(ok, v, oa_ptr)
    ticket_masked = arith.andi(b, ticket, 1, int32)
    b.if_(arith.cmpi(b, ICmp.NE, ticket_masked, 0, int32), merge)
    return name, b.func(name, max_threads=32 * WPC)
