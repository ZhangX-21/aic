"""The warp specialized tcgen05 pipeline of the HCA swap-AB GEMMs: the weight rows are the M = 128 of the MMA, the T <= 16
tokens its N. Shared memory from the 1024-aligned base: a ring of S stages (a power of two) of KS slots of `stg` bytes, then per stage a `full` barrier (the
weight TMA's expect_tx arrival + the 32 activation lanes) and an `empty` barrier (the MMA commit both producers wait on before they refill the stage), the
`done` barrier (the last MMA) and the tensor memory slot. Roles (no CTA-wide barrier inside the K loop):
  warp 0, one elect.sync lane   per stage: waits on `full`, issues the stage's MMAs, commits to `empty` (under a thread_id == 0 predicate ptxas wraps every tcgen05
                                op in its own ELECT / BRA.U.ANY loop; after elect.sync it issues them back to back)
  warp 1 lane 0                 the weight by TMA (static data: it does not wait for the upstream kernel)
  warp 3                        the activations by cp.async after griddepcontrol.wait; each lane waits for its own copies D stages behind, fences the async proxy
                                and arrives on `full`
then every warp reads its 32 lanes of the accumulator."""
from aic.core.codegen.dtypes import SHARED_PTR, float32, int1, int32, int32x4, int64, vector as vector_type
from aic.core.codegen.nvgpu.sm100.tcgen05_gemm_ops import tile_base, allocate_tmem, deallocate_tmem, tmem_ptr_from_column
from aic.core.dialects import arith, llvm, nvvm, vector
from aic.core.dialects.arith import ICmp
from aic.core.codegen.nvgpu.sm100.hca.woa_lowering import RingPlan

OPD_HI = (1 << 16) | ((1024 >> 4) << 32) | (1 << 46) | (2 << 61)        # K-major operand, 128 B swizzle, 1024 B between 8-row groups


def _signed64(value):
    return value - (1 << 64) if value >= 1 << 63 else value


class Ring:
    """Emit the producers, consumer and final TMEM read for a validated plan."""

    def __init__(self, b, plan: RingPlan):
        self.b = b
        self.stg = plan.slot_bytes
        self.KS = plan.slots_per_stage
        self.S = plan.stages
        self.D = plan.depth
        self.NG = plan.groups
        layout = plan.layout
        self.base = tile_base(b, layout.shared)
        self.FULL = layout.full
        self.EMPTY = layout.empty
        self.DONE = layout.done
        self.SLOT = layout.slot
        self.thread_x = b.read_thread_x()
        self.wid = arith.shrui(self.b, self.thread_x, 5, int32)
        self.lane = arith.andi(self.b, self.thread_x, 31, int32)
        self.warp0 = arith.cmpi(b, ICmp.ULT, self.thread_x, 32, int32)

    def sh(self, offset):
        """the shared pointer base + offset bytes (an int or an i32)"""
        return self.b.gep(self.base, offset, int32, pointer_type=SHARED_PTR)

    def bar(self, off, st):
        st_scaled = arith.shli(self.b, st, 3, int32)
        off_index = arith.addi(self.b, st_scaled, off, int32)
        return self.sh(off_index)

    def desc(self, offset, hi=OPD_HI):
        """the shared memory descriptor of base + offset (address bits 4 .. 17) with the high bits `hi`"""
        b = self.b
        offset_ptr = self.sh(offset)
        offset_addr = llvm.ptrtoint(b, offset_ptr, SHARED_PTR, int32)
        address = arith.cast(b, offset_addr, int64)
        address_masked = arith.andi(b, address, 0x3FFFF, int64)
        address_high = arith.shrui(b, address_masked, 4, int64)
        return arith.ori(b, address_high, b.i64(_signed64(hi)), int64)

    def setup(self, cols, zero):
        """allocate `cols` tensor memory columns, init the barriers, zero() the slot parts the loads never write (every thread), then the tensor memory address"""
        b = self.b
        i32 = self.b.i32

        def alloc():
            slot_ptr = self.sh(self.SLOT)
            allocate_tmem(b, slot_ptr, cols, nvvm.CTAGroup.CTA_1)

        def init():
            for st in range(self.S):
                value_ptr = self.sh(self.FULL + 8 * st)
                nvvm.mbarrier_init(b, value_ptr, i32(33))
                value_ptr = self.sh(self.EMPTY + 8 * st)
                nvvm.mbarrier_init(b, value_ptr, i32(1))
            done_ptr = self.sh(self.DONE)
            nvvm.mbarrier_init(b, done_ptr, i32(1))
            nvvm.fence_mbarrier_init(b)
        b.if_(self.warp0, alloc)
        b.if_(arith.cmpi(b, ICmp.EQ, self.thread_x, 0, int32), init)
        zero()
        nvvm.fence_proxy(b, nvvm.ProxyKind.ASYNC_SHARED, space=nvvm.SharedSpace.SHARED_CTA)
        nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.BEFORE_THREAD_SYNC)
        nvvm.barrier(b)
        nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC)
        slot_ptr = self.sh(self.SLOT)
        self.tmem = b.ld(slot_ptr, int32, pointer_type=SHARED_PTR)

    def swizzled(self, row, chunk, off):
        """the byte offset of 16 byte chunk `chunk` of row `row` of a 128 B swizzled tile at `off`"""
        row_offset = arith.muli(self.b, row, 128, int32)
        row_masked = arith.andi(self.b, row, 7, int32)
        chunk_xor = arith.xori(self.b, row_masked, chunk, int32)
        row_scaled = arith.shli(self.b, chunk_xor, 4, int32)
        row_index = arith.addi(self.b, row_offset, row_scaled, int32)
        return arith.addi(self.b, row_index, off, int32)

    def zero4(self, offset):
        """16 zero bytes at base + offset in every slot"""
        b = self.b
        z = vector.from_elements(b, [b.i32(0)] * 4, int32x4)
        for sl in range(self.KS * self.S):
            offset_index = arith.addi(self.b, offset, sl * self.stg, int32)
            offset_ptr = self.sh(offset_index)
            b.st(z, offset_ptr, int32x4, alignment=16, pointer_type=SHARED_PTR)

    def zero_rows(self, T, off):
        """the rows >= T of the 16-row B tile at `off` (thread t: row t / 8, chunk t % 8)"""
        r16 = arith.shrui(self.b, self.thread_x, 3, int32)

        def emit_zero4():
            thread_id_masked = arith.andi(self.b, self.thread_x, 7, int32)
            r16_swizzled = self.swizzled(r16, thread_id_masked, off)
            return self.zero4(r16_swizzled)

        self.b.if_(arith.cmpi(self.b, ICmp.UGE, r16, T, int32), emit_zero4)

    def wait_empty(self, g):
        """the stage of K group g, once the MMAs of group g - S have released it"""
        b = self.b
        st = arith.andi(self.b, g, self.S - 1, int32)
        g_high = arith.shrui(self.b, g, self.S.bit_length() - 1, int32)
        g_index = arith.addi(self.b, g_high, 1, int32)
        parity = arith.andi(self.b, g_index, 1, int32)
        b.if_(arith.cmpi(b, ICmp.UGE, g, self.S, int32), lambda: b.wait_parity(self.bar(self.EMPTY, st), parity))
        return st

    def run(self, mmas, weights, activations):
        """the three roles; each argument is called once in its role's branch (its loop invariant setup) and returns the per K group body:
          mmas() -> issue(g, so, first)          so: the stage's offset in descriptor units (i64), first: the i1 `accumulate` of the group's first MMA
          weights() -> load(g, full, so)         so: the stage's byte offset (i32); arrives on `full` itself (expect_tx)
          activations() -> copy(g, so)           so: the stage's byte offset (i32); this lane's cp.asyncs of group g
        """
        b = self.b
        i32 = self.b.i32
        stage = lambda st: arith.muli(self.b, st, self.KS * self.stg, int32)

        def mma_role():
            issue = mmas()

            def group(g):
                st = arith.andi(self.b, g, self.S - 1, int32)
                full_bar = self.bar(self.FULL, st)
                g_high = arith.shrui(self.b, g, self.S.bit_length() - 1, int32)
                g_masked = arith.andi(self.b, g_high, 1, int32)
                b.wait_parity(full_bar, g_masked)
                nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC)
                st_high = arith.shrui(self.b, stage(st), 4, int32)
                issue(g, arith.cast(b, st_high, int64), arith.cmpi(b, ICmp.NE, g, 0, int32))
                nvvm.tcgen05_commit(b, self.bar(self.EMPTY, st), group=nvvm.CTAGroup.CTA_1)
            b.for_(i32(0), i32(self.NG), i32(1), group, ty=int32)
            done_ptr = self.sh(self.DONE)
            nvvm.tcgen05_commit(b, done_ptr, group=nvvm.CTAGroup.CTA_1)

        def weight_role():
            load = weights()

            def group(g):
                st = self.wait_empty(g)
                load(g, self.bar(self.FULL, st), stage(st))
            b.for_(i32(0), i32(self.NG), i32(1), group, ty=int32)

        def activation_role():
            nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)
            copy = activations()
            D = self.D

            def arrive(g):
                g_masked = arith.andi(self.b, g, self.S - 1, int32)
                return nvvm.mbarrier_arrive(b, self.bar(self.FULL, g_masked))

            def group(g):
                empty_slot = self.wait_empty(g)
                copy(g, stage(empty_slot))
                nvvm.cp_async_commit_group(b)

                def release():
                    nvvm.cp_async_wait_group(b, D)
                    nvvm.fence_proxy(b, nvvm.ProxyKind.ASYNC_SHARED, space=nvvm.SharedSpace.SHARED_CTA)
                    g_minus_d = arith.subi(self.b, g, D, int32)
                    arrive(g_minus_d)
                b.if_(arith.cmpi(b, ICmp.UGE, g, D, int32), release)
            b.for_(i32(0), i32(self.NG), i32(1), group, ty=int32)
            nvvm.cp_async_wait_group(b, 0)
            nvvm.fence_proxy(b, nvvm.ProxyKind.ASYNC_SHARED, space=nvvm.SharedSpace.SHARED_CTA)
            for g in range(max(self.NG - D, 0), self.NG):
                arrive(i32(g))
        wid_eq_1 = arith.cmpi(b, ICmp.EQ, self.wid, 1, int32)
        lane_eq_0 = arith.cmpi(b, ICmp.EQ, self.lane, 0, int32)
        producer = arith.andi(b, wid_eq_1, lane_eq_0, int1)
        b.if_(self.warp0, lambda: b.if_(nvvm.elect_sync(b), mma_role),
              lambda: b.if_(producer, weight_role, lambda: b.if_(arith.cmpi(b, ICmp.EQ, self.wid, 3, int32), activation_role)))

    def accumulators(self, T, launch_dependents=True):
        """after the last MMA: this thread's tensor memory lane, columns 0 .. T - 1, as f32"""
        b = self.b
        done_ptr = self.sh(self.DONE)
        b.wait_parity(done_ptr, b.i32(0))
        if launch_dependents:
            nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)
        nvvm.bar_warp_sync(b, b.i32(-1))
        nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC)
        wid_shifted = arith.shli(self.b, self.wid, 21, int32)
        raw_base = arith.addi(self.b, wid_shifted, self.tmem, int32)
        wid_ptr = tmem_ptr_from_column(b, raw_base)
        raw = nvvm.tcgen05_ld(b, wid_ptr, nvvm.Tcgen05LdStShape.SHAPE_32X32B, vector_type(16, int32))
        nvvm.tcgen05_wait(b, nvvm.Tcgen05WaitKind.LOAD)

        def compute_bitcast(j):
            raw_element = vector.extract(b, raw, [j], vector_type(16, int32), int32)
            return arith.bitcast(b, raw_element, int32, float32)

        return [compute_bitcast(j) for j in range(T)]

    def free(self, cols):
        b = self.b
        nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.BEFORE_THREAD_SYNC)
        nvvm.barrier(b)

        b.if_(self.warp0, lambda: deallocate_tmem(b, self.tmem, cols, nvvm.CTAGroup.CTA_1))
