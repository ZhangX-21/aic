"""Rank-zero index broadcast using the gather workspace's two phases."""

from aic.core.codegen.dtypes import GLOBAL_PTR, int32, int32x4, int64
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.nvgpu.sm100.communication.agpush import GatherPlane
from aic.core.dialects import arith, vector
from aic.core.dialects.arith import ICmp


def gen_bcast_kernel(plan, *, name="mla_topk_bcast"):
    vectors = plan.vectors
    b = KernelBuilder([GLOBAL_PTR] * 7 + [int64] * 2)
    data, *ws, recv, counter, rank, slot = b.args
    plane = GatherPlane(b, ws, recv, counter, slot)
    leader = arith.cmpi(b, ICmp.EQ, plane.first, 0, int32)

    def each(body):
        if plan.single_pass:
            valid = arith.cmpi(b, ICmp.ULT, plane.first, vectors, int32)
            b.if_(valid, lambda: body(plane.wide(plane.first, 16)))
        else:
            plane.each(vectors, body)

    def send(off):
        # Tag each half with bit 16 so even INT_MIN and zero travel losslessly.
        words = plane.load(data, off)
        low = [arith.ori(b, arith.andi(b, w, 65535, int32), 65536, int32) for w in words]
        high = [arith.ori(b, arith.shrui(b, w, 16, int32), 65536, int32) for w in words]
        dst = arith.addi(b, off, plane.phase, int64)
        for target in ws[1:]:
            b.store_relaxed_sys(b.gep(target, dst), low)
            b.store_relaxed_sys(b.gep(target, arith.addi(b, dst, slot, int64)), high)

    def receive(off):
        low = plane.consume(off)
        high = plane.consume(arith.addi(b, off, slot, int64))
        words = [arith.ori(b, arith.andi(b, lo, 65535, int32), arith.shli(b, hi, 16, int32), int32)
                 for lo, hi in zip(low, high)]
        b.st(vector.from_elements(b, words, int32x4), b.gep(data, off), int32x4, alignment=16)

    def announce():
        offset = arith.addi(b, plane.phase, arith.muli(b, rank, slot, int64), int64)
        b.store_relaxed_sys(b.gep(ws[0], offset), [b.i32(1)] * 4)

    # Receiver slots 0 and 1 hold the payload. Slot 2 holds the release.
    release = arith.muli(b, slot, 2, int64)

    def wait_peers():
        for peer in range(1, 4):
            plane.consume(arith.muli(b, slot, peer, int64))

        dst = arith.addi(b, plane.phase, release, int64)
        for target in ws[1:]:
            b.store_relaxed_sys(b.gep(target, dst), [b.i32(1)] * 4)

    def root():
        each(send)
        # Before advancing, every peer must have entered this invocation.
        # Therefore the previous phase is free on every rank.
        b.if_(leader, wait_peers)

    def peer():
        b.if_(leader, announce)
        each(receive)
        # A following gather can overwrite the previous phase from any rank.
        def wait_release():
            plane.consume(release)

        b.if_(leader, wait_release)

    b.if_(arith.cmpi(b, ICmp.EQ, rank, 0, int64), root)
    b.if_(arith.cmpi(b, ICmp.NE, rank, 0, int64), peer)
    plane.finish()
    return name, b.func(name)
