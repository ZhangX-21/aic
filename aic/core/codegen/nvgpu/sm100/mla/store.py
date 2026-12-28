"""Quantize four groups per token or scatter previously packed rows."""
from aic.core.codegen.dtypes import GLOBAL_PTR, float32, int32, int32x2, int32x4, int64
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.nvgpu.common.memory import byte_offset
from aic.core.codegen.nvgpu.sm100.mla.fusion import quantize_nope_word
from aic.core.codegen.packing import bf16_halves, words
from aic.core.dialects import arith, nvvm
from aic.core.dialects.arith import ICmp


def _row(b, ptr, token, stride):
    return b.gep(ptr, byte_offset(b, token, stride))


def _slot(b, indices, token, p):
    if p.loc64:
        return b.ld(_row(b, indices, token, 8), int64, alignment=8)
    value = b.ld(_row(b, indices, token, 4), int32, alignment=4)
    return arith.extsi(b, value, int32, int64)


def emit_quant(plan, *, fused):
    p = plan.problem
    b = KernelBuilder([GLOBAL_PTR] * 4)
    nope, rope, dst, aux = b.args
    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)
    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)
    t = b.read_thread_x()
    token = b.i32(0) if p.tokens == 1 else b.read_block_x()
    if plan.grid[1] > 1:
        t = arith.addi(b, t, arith.muli(b, b.read_block_y(), plan.block[0], int32), int32)
    if fused:
        loc = _slot(b, aux, token, p)
    src = _row(b, nope, token, 1024)
    row = b.ld(_row(b, src, t, 8), int32x2, alignment=8)
    lane = arith.andi(b, t, 31, int32)
    rot = _row(b, rope, token, p.rope_stride * 2)
    value = b.ld(_row(b, rot, lane, 4), int32, alignment=4)
    code, scale = quantize_nope_word(b, [v for w in words(b, row, 2) for v in bf16_halves(b, w)])

    def write():
        if fused:
            base = _row(b, dst, loc, p.cache_stride)
            suffix = b.gep(base, 528)
        else:
            base = _row(b, dst, token, 528)
            suffix = _row(b, aux, token, 128)
        b.st(code, _row(b, base, t, 4), int32, alignment=4)
        warp = arith.shrui(b, t, 5, int32)

        def store_scale():
            b.st(scale, _row(b, base, warp, 4), float32, offset=512, alignment=4)

        def copy_rope():
            b.st(value, _row(b, suffix, t, 4), int32, alignment=4)

        b.if_(arith.cmpi(b, ICmp.EQ, lane, 0, int32), store_scale)
        b.if_(arith.cmpi(b, ICmp.EQ, warp, 0, int32), copy_rope)

    if fused:
        b.if_(arith.cmpi(b, ICmp.NE, loc, 0, int64), write)
    else:
        write()
    return b.func("mla_store" if fused else "mla_kquant", max_threads=plan.block[0])


def emit_scatter(plan):
    if plan.block[0] == 32:
        return _scatter_warp(plan)
    return _scatter_words(plan)


def _scatter_words(plan):
    b = KernelBuilder([GLOBAL_PTR] * 4)
    nope, rope, dst, indices = b.args
    lane, token = b.read_thread_x(), b.read_block_x()
    # Exactly 132 packed key/scale words followed by 32 rotary words.
    # Select before the load so neither source needs tail padding.
    prefix = _row(b, _row(b, nope, token, 528), lane, 4)
    offset = arith.subi(b, lane, 132, int32)
    suffix = _row(b, _row(b, rope, token, 128), offset, 4)
    addr = arith.select(b, arith.cmpi(b, ICmp.ULT, lane, 132, int32), prefix, suffix, GLOBAL_PTR)

    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)
    loc = _slot(b, indices, token, plan.problem)
    data = b.ld(addr, int32, alignment=4)
    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)

    def write():
        base = _row(b, dst, loc, plan.problem.cache_stride)
        b.st(data, _row(b, base, lane, 4), int32, alignment=4)

    b.if_(arith.cmpi(b, ICmp.NE, loc, 0, int64), write)
    return b.func("mla_setkv", max_threads=plan.block[0])


def _scatter_warp(plan):
    b = KernelBuilder([GLOBAL_PTR] * 4 + [int64])
    nope, rope, dst, indices, skip = b.args
    lane, token = b.read_thread_x(), b.read_block_x()
    src = _row(b, nope, token, 528)
    prefix = _row(b, src, lane, 16)
    # Fold unused lanes onto valid rotary vectors. Only lanes 0..8
    # publish the tail, with lane zero owning the scale vector.
    index = arith.andi(b, arith.subi(b, lane, 1, int32), 7, int32)
    suffix = _row(b, _row(b, rope, token, 128), index, 16)
    addr = arith.select(b, arith.cmpi(b, ICmp.EQ, lane, 0, int32),
                        b.gep(src, 512), suffix, GLOBAL_PTR)
    second = arith.cmpi(b, ICmp.ULE, lane, 8, int32)

    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)
    loc = _slot(b, indices, token, plan.problem)
    data = b.ld(prefix, int32x4, alignment=16)
    tail = b.ld(addr, int32x4, alignment=16)

    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)

    def write():
        base = _row(b, dst, loc, plan.problem.cache_stride)
        ptr = _row(b, base, lane, 16)
        b.st(data, ptr, int32x4, alignment=16)
        b.if_(second, lambda: b.st(tail, ptr, int32x4, offset=512, alignment=16))

    b.if_(arith.cmpi(b, ICmp.NE, loc, skip, int64), write)
    return b.func("mla_setkv", max_threads=plan.block[0])
