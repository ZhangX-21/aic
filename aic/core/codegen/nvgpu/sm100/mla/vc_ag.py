"""Fuse VC with TP4 gather. Each block polls only vectors pushed by its peer tiles."""
from aic.core.codegen.dtypes import GLOBAL_PTR, SHARED_PTR, bfloat16, float32, int32, int32x4, int64
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.nvgpu.sm100.communication.agpush import GatherPlane, sanitize
from aic.core.codegen.nvgpu.sm100.mla.bmm import bmm_tile
from aic.core.codegen.packing import words
from aic.core.dialects import arith, nvvm
from aic.core.dialects.arith import ICmp


def gen_vcag_kernel(plan, name="mla_vc_ag"):
    p = plan.vc.problem
    T, H, N, NC = p.tokens, p.heads, p.n, plan.vc.nc
    W = 4
    THREADS = plan.vc.block[0]
    VPR = NC // 8
    NTL = N // NC
    VROW = N // 8
    RING = plan.vc.smem
    smem_bytes = plan.smem
    b = KernelBuilder([GLOBAL_PTR] * 9 + [int64] * 2)
    attn, wvc, out, *ws = b.args[:7]
    recv, counter, rank, slot = b.args[7:]
    thread_x = b.read_thread_x()
    grid_size_x = b.read_grid_size_x()
    smem = b.smem_ptr(smem_bytes)
    sh = lambda offset: b.gep(smem, offset, int32, pointer_type=SHARED_PTR)
    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)     # PDL: ATTN comes from the combine grid
    plane = GatherPlane(b, ws, recv, counter, slot)
    rank_offset = arith.muli(b, rank, plan.vectors * 16, int64)
    dst = arith.addi(b, rank_offset, plane.phase, int64)      # this rank's slice of the plane
    warp = arith.shrui(b, thread_x, 5, int32)
    lane = arith.andi(b, thread_x, 31, int32)
    g = arith.shrui(b, lane, 2, int32)
    tg = arith.andi(b, lane, 3, int32)

    def threads(n, body):
        """body(i) for the indices i = thread_id, thread_id + THREADS, ... below n"""
        for k in range(-(-n // THREADS)):
            i = arith.addi(b, thread_x, THREADS * k, int32)
            b.if_(arith.cmpi(b, ICmp.ULT, i, n, int32), lambda i=i: body(i))

    def tile(t):
        nc = arith.andi(b, t, NTL - 1, int32)
        bh = arith.shrui(b, t, NTL.bit_length() - 1, int32)
        acc = bmm_tile(b, smem, attn, wvc, thread_x, bh, nc, plan.vc)
        # epilogue -> shared memory [T, NC] bf16 at RING: c0 (n g, t 2 tg), c1 (n g, t 2 tg + 1), c2 (n g + 8, t 2 tg), c3 (n g + 8, t 2 tg + 1)
        tg_scaled = arith.shli(b, tg, 1, int32)
        warp_scaled = arith.shli(b, warp, 4, int32)
        t0 = tg_scaled
        colb = arith.addi(b, warp_scaled, g, int32)
        for gr in range(len(acc)):
            for ci, (tr, nadd) in enumerate(((t0, 0), (arith.addi(b, t0, 1, int32), 0), (t0, 8), (arith.addi(b, t0, 1, int32), 8))):
                tk = arith.addi(b, tr, 8 * gr, int32)
                col = arith.addi(b, colb, nadd, int32)
                tk_offset = arith.muli(b, tk, NC * 2, int32)
                col_scaled = arith.shli(b, col, 1, int32)
                at_base = arith.addi(b, tk_offset, col_scaled, int32)
                at_base_2 = arith.addi(b, at_base, RING, int32)
                at = sh(at_base_2)

                def emit_st(v=acc[gr][ci], at=at):
                    v_bf16 = arith.truncf(b, v, float32, bfloat16)
                    return b.st(v_bf16, at, bfloat16, alignment=2, pointer_type=SHARED_PTR)

                b.if_(arith.cmpi(b, ICmp.ULT, tk, T, int32), emit_st)
        nvvm.barrier(b)

        def push(i):                   # vector kk of tile row tt to o_local's vector (bh, tt, nc * VPR + kk) on every rank
            tt = arith.shrui(b, i, VPR.bit_length() - 1, int32)
            kk = arith.andi(b, i, VPR - 1, int32)
            bh_offset = arith.muli(b, bh, T, int32)
            vid_base = arith.addi(b, bh_offset, tt, int32)
            vrow_offset = arith.muli(b, vid_base, VROW, int32)
            nc_offset = arith.muli(b, nc, VPR, int32)
            vid_base_2 = arith.addi(b, vrow_offset, nc_offset, int32)
            vid = arith.addi(b, vid_base_2, kk, int32)
            tt_offset = arith.muli(b, tt, NC * 2, int32)
            kk_scaled = arith.shli(b, kk, 4, int32)
            v_base = arith.addi(b, tt_offset, kk_scaled, int32)
            v_base_2 = arith.addi(b, v_base, RING, int32)
            tt_ptr = sh(v_base_2)
            tt_value = b.ld(tt_ptr, int32x4, alignment=16, pointer_type=SHARED_PTR)
            v = words(b, tt_value)
            vid_i64 = plane.wide(vid, 16)
            plane.push(arith.addi(b, vid_i64, dst, int64), [sanitize(b, x) for x in v])
        threads(T * VPR, push)
        nvvm.barrier(b)

        def poll(i):                   # the four ranks' copies of this tile's rows: o_full vector (rank, bh, tt, nc * VPR + kk); spins only on own rows
            rk = arith.divui(b, i, T * VPR, int32)
            rk_offset = arith.muli(b, rk, T * VPR, int32)
            rem = arith.subi(b, i, rk_offset, int32)
            tt = arith.shrui(b, rem, VPR.bit_length() - 1, int32)
            kk = arith.andi(b, rem, VPR - 1, int32)
            rk_offset = arith.muli(b, rk, H, int32)
            vid_base = arith.addi(b, rk_offset, bh, int32)
            t_offset = arith.muli(b, vid_base, T, int32)
            vid_base_2 = arith.addi(b, t_offset, tt, int32)
            vrow_offset = arith.muli(b, vid_base_2, VROW, int32)
            nc_offset = arith.muli(b, nc, VPR, int32)
            vid_base_3 = arith.addi(b, vrow_offset, nc_offset, int32)
            vid = arith.addi(b, vid_base_3, kk, int32)
            plane.receive(plane.wide(vid, 16), out, list)
        threads(W * T * VPR, poll)

    def step(t):
        tile(t)
        return (arith.addi(b, t, grid_size_x, int32),)

    if plan.push.blocks >= plan.tiles:
        block = b.read_block_x()
        b.if_(arith.cmpi(b, ICmp.ULT, block, plan.tiles, int32), lambda: tile(block))
    else:
        b.while_(lambda t: (arith.cmpi(b, ICmp.ULT, t, plan.tiles, int32), t), step, [(b.read_block_x(), int32)], [int32])
    plane.finish()
    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)
    return name, b.func(name, max_threads=THREADS), smem_bytes
