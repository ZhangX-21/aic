"""group_quant_ue8m0 kernel (aic/importer/quant.py): per-token-group FP8 quantization with packed UE8M0 scales.

One warp handles one (token, pack) with a pack = 4 groups of 128 = 512 consecutive elements: every lane loads 16 bf16 (two 16-byte vectors), the
absolute maximum of a group is combined over the 8 lanes that hold it (xor shuffles), the exponent, the power-of-two multiplier, the saturating
conversion to e4m3 and two 8-byte stores follow in registers, and each group leader writes its own byte of the little-endian scale word.
The arithmetic is that of the library kernel (per_token_group_quant.cuh): see _quantize_groups in aic/importer/quant.py.
"""

from aic.core.codegen.dtypes import (
    bfloat16,
    index,
    int16,
    int32x4,
    int64,
    int8,
    memref_type,
    vector as vector_type,
)
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.nvgpu.common.ue8m0 import encode_pairs, exponent, group_max
from aic.core.codegen.nvgpu.generic.group_quant_lowering import GroupQuantPlan, lower_group_quant
from aic.core.codegen.packing import words
from aic.core.dialects import arith, memref, nvvm, vector
from aic.core.dialects.arith import ICmp

from aic.core.codegen.nvgpu.generic.operands import GroupQuantMatch
from aic.sched.nvgpu.common.group_quant import group_quant_schedule
from aic.sched.nvgpu.target import NvidiaTarget, resolve_chip


def gen_group_quant(prog, match: GroupQuantMatch, idx=0, *, chip=None):
    schedule = group_quant_schedule(match.problem, sm100=NvidiaTarget(resolve_chip(chip)).is_sm100)
    plan = lower_group_quant(match, schedule)
    spec = emit_group_quant(prog, idx, match.source, match.codes, match.scales, plan)
    # Whole graph consumed. Do not allocate the logical reductions and broadcasts.
    prog.arrays[:] = spec.arrays
    return spec


def emit_group_quant(prog, idx, x, q, s, plan: GroupQuantPlan):
    from aic.core.codegen.nvgpu.spec import KernelSpec, kernel_symbol

    T, K, P = plan.problem.tokens, plan.problem.columns, plan.problem.packs
    xty = x.mr()
    qty = memref_type((T, K), int8, strides=(plan.code_stride, 1))
    sty = memref_type((T, P, 4), int8, strides=(4, plan.scale_pitch_bytes, 1))

    b = KernelBuilder([xty, qty, sty])
    m_x, m_q, m_s = zip(b.args, b.arg_types, strict=True)

    block_x = b.block_x_index()
    thread_x = b.thread_x_index()
    warp = arith.divui(b, thread_x, 32, index)
    lane = arith.remui(b, thread_x, 32, index)
    if plan.schedule.warps != P:
        block_x_offset = arith.muli(b, block_x, plan.schedule.warps, index)
        gw = arith.addi(b, block_x_offset, warp, index)

    def pack():
        if plan.schedule.warps == P:
            t, p = block_x, warp
        else:
            t = arith.divui(b, gw, P, index)
            p = arith.remui(b, gw, P, index)
        if plan.prefetch_rows:
            _prefetch(b, m_x, lane, t, p, plan)
        p_offset = arith.muli(b, p, 512, index)
        # Eight lanes cover a 128-element group in two contiguous half-rows.
        group = arith.divui(b, lane, 8, index)
        lane_offset = arith.addi(
            b, arith.muli(b, lane, 8, index), arith.muli(b, group, 64, index), index
        )
        col = arith.addi(b, p_offset, lane_offset, index)
        columns = (col, arith.addi(b, col, 64, index))
        vecs = [
            vector.load(b, m_x, [t, cc], vector_type(8, bfloat16), alignment=16) for cc in columns
        ]
        vals, maximum = _group_max(b, vecs, plan.schedule.sm100)
        exp = exponent(b, maximum)
        codes = _encode(b, vals, exp)
        for value, cc in zip(codes, columns, strict=True):
            vector.store(b, value, m_q, [t, cc], vector_type(8, int8), alignment=8)
        leader = arith.cmpi(b, ICmp.EQ, arith.remui(b, lane, 8, index), 0, index)
        byte = arith.cast(b, exp, int8)
        b.if_(leader, lambda: memref.store(b, byte, m_s, [t, p, group]))

    if plan.schedule.pdl:
        nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)
    if T * P % plan.schedule.warps:
        b.if_(arith.cmpi(b, ICmp.ULT, gw, T * P, index), pack)
    else:
        pack()
    if plan.schedule.pdl:
        nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)
    name = f"{kernel_symbol(idx)}_group_quant_ue8m0"
    spec = KernelSpec(name, b.func(name), [x, q, s], plan.grid, plan.block, prog.stmts[0])
    spec.pdl = plan.schedule.pdl
    spec.input_alignment = {x.ssa: 16}
    return spec


def _prefetch(b, source, lane, t, p, plan):
    """One lane fetches a future 512-element pack into L2 on dense inputs."""
    ahead = plan.prefetch_rows
    leader = arith.cmpi(b, ICmp.EQ, lane, 0, index)
    in_bounds = arith.cmpi(b, ICmp.ULT, t, plan.problem.tokens - ahead, index)

    def issue():
        row = arith.addi(b, t, ahead, index)
        base = memref.extract_aligned_pointer_as_index(b, source)
        offset = arith.addi(b, arith.muli(b, row, plan.problem.columns * 2), arith.muli(b, p, 1024))
        ptr = b.global_ptr(arith.cast(b, arith.addi(b, base, offset), int64))
        nvvm.cp_async_bulk_prefetch(b, ptr, b.i32(1024))

    b.if_(arith.andi(b, leader, in_bounds), issue)


def _group_max(b, vecs, packed_abs):
    # Fold absolute value into packed maxima. XOR signs never affect the next
    # magnitude comparison, and are cleared once before the scalar reduction.
    vals = []
    for v in vecs:
        vals.extend(words(b, vector.bitcast(b, v, vector_type(8, bfloat16), int32x4)))
    return vals, group_max(b, vals, (4, 2, 1), packed_abs=packed_abs)


def _encode(b, vals, exp):
    codes = encode_pairs(b, vals, exp)
    return [
        vector.bitcast(
            b,
            vector.from_elements(b, part, vector_type(4, int16)),
            vector_type(4, int16),
            vector_type(8, int8),
        )
        for part in (codes[:4], codes[4:])
    ]
