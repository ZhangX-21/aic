"""BF16 head gather with two alternating Lamport slots."""
import functools

from aic.core.codegen.dtypes import GLOBAL_PTR, int1, int32, int32x4, int64
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.packing import words
from aic.core.dialects import arith, nvvm, vector
from aic.core.dialects.arith import ICmp

from .multicast import sanitize
from .push import PushPlane


class GatherPlane(PushPlane):
    def each(self, n, body):
        """body(16 vid, i64) for the thread's vectors vid = first, first + stride, ... below n"""
        b = self.b

        def step(vid):
            body(self.wide(vid, 16))
            return (arith.addi(b, vid, self.stride, int32),)
        b.while_(lambda vid: (arith.cmpi(b, ICmp.ULT, vid, n, int32), vid), step, [(self.first, int32)], [int32])

    def push(self, offset, values):
        """the four i32 values stored (st.relaxed.sys) at byte `offset` (i64, phase included) of every workspace"""
        for ws in self.workspaces:
            self.b.store_relaxed_sys(self.b.gep(ws, offset), values)

    def wait_words(self, offset):
        """Wait for all four nonzero words in the current phase."""
        b = self.b
        recv_ptr = b.gep(self.recv, self.phase)
        src = b.gep(recv_ptr, offset)

        def arrived():
            v = b.load_relaxed_sys(src)
            missing = [arith.cmpi(b, ICmp.EQ, x, 0, int32) for x in v]
            return (functools.reduce(lambda x, y: arith.ori(b, x, y, int1), missing), *v)
        v = b.while_(arrived, lambda *v: (), (), [int32] * 4)
        return src, v

    def clear(self, src):
        b = self.b
        v4_vec = vector.from_elements(b, [b.i32(0)] * 4, int32x4)
        b.st(v4_vec, src, int32x4, alignment=16)

    def consume(self, offset):
        src, words = self.wait_words(offset)
        self.clear(src)
        return words

    def receive(self, offset, out, decode):
        b = self.b
        src, v = self.wait_words(offset)
        v_vec = vector.from_elements(b, decode(v), int32x4)
        out_ptr = b.gep(out, offset)
        b.st(v_vec, out_ptr, int32x4, alignment=16)
        self.clear(src)

    def load(self, pointer, offset):
        """the four i32 words of the 16 byte vector at pointer + offset"""
        pointer_ptr = self.b.gep(pointer, offset)
        pointer_value = self.b.ld(pointer_ptr, int32x4, alignment=16)
        return words(self.b, pointer_value)


def gen_agpush_kernel(plan, *, name="mla_ag_push", local_rank=None):
    vectors = plan.vectors
    b = KernelBuilder([GLOBAL_PTR] * 8 + [int64] * 2)
    inp, out, *ws, recv, counter, rank, slot = b.args
    if plan.pdl:
        nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)
    plane = GatherPlane(b, ws, recv, counter, slot)
    rank_offset = arith.muli(b, rank, vectors * 16, int64)
    dst = arith.addi(b, rank_offset, plane.phase, int64)

    def each(count, body):
        if plan.single_pass:
            valid = arith.cmpi(b, ICmp.ULT, plane.first, count, int32)
            b.if_(valid, lambda: body(plane.wide(plane.first, 16)))
        else:
            plane.each(count, body)

    # Issue the single-pass input load before branching on active senders.
    # This allows it to overlap the epoch read without touching inactive rows.
    prefetched = None
    if plan.single_pass and local_rank is not None:
        valid = arith.cmpi(b, ICmp.ULT, plane.first, vectors, int32)
        prefetched = b.ld_if(valid, b.gep(inp, plane.wide(plane.first, 16)), count=4)

    def publish(off):
        payload = plane.load(inp, off) if prefetched is None else prefetched
        values = [sanitize(b, x) for x in payload]
        target = arith.addi(b, off, dst, int64)
        for peer, pointer in enumerate(ws):
            if peer != local_rank:
                b.store_relaxed_sys(b.gep(pointer, target), values)
        if local_rank is not None:
            # The local slice must use the same signed-zero encoding as remote ranks.
            local = b.gep(out, arith.addi(b, off, rank_offset, int64))
            b.st(vector.from_elements(b, values, int32x4), local, int32x4, alignment=16)

    def receive(off):
        if local_rank is not None:
            # Compact the three peer slices, skipping the local rank in physical storage.
            after = arith.cmpi(b, ICmp.UGE, off, local_rank * vectors * 16, int64)
            off = arith.select(b, after, arith.addi(b, off, vectors * 16, int64), off, int64)
        src, values = plane.wait_words(off)
        b.st(vector.from_elements(b, values, int32x4), b.gep(out, off), int32x4, alignment=16)
        b.store_relaxed_sys(src, [b.i32(0)] * 4)

    each(vectors, publish)
    if plan.pdl:
        nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)
    each((4 if local_rank is None else 3) * vectors, receive)
    plane.finish()
    return name, b.func(name)
