"""Emit one window row per block or one expanded request per warp."""
from aic.core.codegen.dtypes import GLOBAL_PTR, int1, int32, int64
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.nvgpu.common.memory import byte_offset
from aic.core.dialects import arith, nvvm
from aic.core.dialects.arith import ICmp


def address(b, ptr, index):
    return b.gep(ptr, byte_offset(b, index, 4))


def emit_window(plan):
    window, page, mapped, ragged = plan.variant
    threads = plan.threads
    b = KernelBuilder([GLOBAL_PTR] * 6 + [int64] * 5)
    seq, table, rows, slots, lens, indexer = b.args[:6]
    total, live, height, width, stride = b.args[6:]
    row, lane = b.read_block_x(), b.read_thread_x()
    a = arith.on(b)

    def read(ptr, i):
        return b.ld(address(b, ptr, i), int32, alignment=4)

    def write(ptr, i, value):
        b.st(value, address(b, ptr, i), int32, alignment=4)

    # Lengths may cover more requests than the slot buffer.
    i = a.addi(a.muli(row, threads, int32), lane, int32)
    b.if_(a.cmpi(ICmp.ULT, i, a.trunci(live, int64, int32), int32),
          lambda: write(indexer, i, a.maxsi(a.subi(read(seq, i), window, int32), 0, int32)))

    def fill():
        valid = a.cmpi(ICmp.ULT, row, a.trunci(live, int64, int32), int32)
        length = b.if_(valid, lambda: read(seq, row), lambda: b.i32(0), [int32])
        length = a.maxsi(length, 0, int32)
        count = a.minsi(length, window, int32)
        b.if_(a.cmpi(ICmp.EQ, lane, 0, int32), lambda: write(lens, row, count))
        source = b.if_(valid, lambda: read(rows, row), lambda: b.i32(0), [int32]) if mapped else row
        pos = a.addi(a.subi(length, count, int32), lane, int32)
        keep = a.cmpi(ICmp.ULT, lane, count, int32)
        if ragged:
            value = a.select(keep, a.addi(source, pos, int32), b.i32(-1), int32)
        else:
            col = a.shrui(pos, page.bit_length() - 1, int32)
            r = a.extsi(source, int32, int64)
            c = a.extsi(col, int32, int64)
            keep = a.andi(keep, a.cmpi(ICmp.ULT, r, height, int64), int1)
            keep = a.andi(keep, a.cmpi(ICmp.ULT, c, width, int64), int1)

            def lookup():
                idx = a.addi(a.muli(r, stride, int64), c, int64)
                page_id = b.ld(b.gep(table, a.muli(idx, 4, int64)), int32, alignment=4)
                return a.addi(a.muli(page_id, page, int32), a.andi(pos, page - 1, int32), int32)

            value = b.if_(keep, lookup, lambda: b.i32(-1), [int32])
        offset = a.addi(a.muli(row, window, int32), lane, int32)
        b.if_(a.cmpi(ICmp.ULT, lane, window, int32), lambda: write(slots, offset, value))

    b.if_(a.cmpi(ICmp.ULT, row, a.trunci(total, int64, int32), int32), fill)
    return b.func("mla_window_rows", max_threads=threads)


def emit_expand(plan):
    threads = plan.threads
    b = KernelBuilder([GLOBAL_PTR] * 3 + [int64])
    ext, seq, dst, capacity = b.args
    row, lane = b.read_block_x(), b.read_thread_x()
    a = arith.on(b)

    def prefix(i, acc):
        return a.addi(acc, b.ld(address(b, ext, i), int32, alignment=4), int32)

    partial = b.for_(lane, row, b.i32(threads), prefix, [(b.i32(0), int32)], ty=int32)
    offset = nvvm.redux_sync(b, nvvm.ReductionKind.ADD, partial, b.i32(-1), int32)
    count = b.ld(address(b, ext, row), int32, alignment=4)
    base = a.subi(b.ld(address(b, seq, row), int32, alignment=4), count, int32)

    def store(j):
        i = a.addi(offset, j, int32)
        value = a.maxsi(a.addi(a.addi(base, j, int32), 1, int32), 0, int32)
        b.if_(a.cmpi(ICmp.ULT, i, a.trunci(capacity, int64, int32), int32),
              lambda: b.st(value, address(b, dst, i), int32, alignment=4))

    b.for_(lane, count, b.i32(threads), store, ty=int32)
    return b.func("mla_seqlens_expand", max_threads=threads)
