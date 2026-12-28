"""One warp per MLA indexer query head on SM100."""
from aic.core.codegen.nvgpu.common.indexer import indexer_transform, pack_indexer_codes
from aic.core.codegen.dtypes import GLOBAL_PTR, float32, float32x4, bfloat16, int16x2, bfloat16x4, int32, int64
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.dialects import arith, nvvm, vector
from aic.core.dialects.arith import ICmp


def gen_indexer_q_kernel(plan, name="mla_indexer_q"):
    H, WS, WSCALE = plan.problem.heads, plan.problem.stride, plan.problem.scale
    b = KernelBuilder([GLOBAL_PTR] * 6)                       # Q, Q_FP8, WEIGHT, WEIGHTS_OUT, COS_SIN, POS
    Q, QF, WT, WO, CS, POS = b.args
    f = b.f32

    def at(base, i, n):
        i_i64 = arith.cast(b, i, int64)
        i_offset = arith.muli(b, i_i64, n, int64)
        return b.gep(base, i_offset)

    thread_x = b.read_thread_x()
    block_x = b.read_block_x()
    block_x_offset = arith.muli(b, block_x, plan.warps, int32)
    thread_id_high = arith.shrui(b, thread_x, 5, int32)
    wid = arith.addi(b, block_x_offset, thread_id_high, int32)
    lane = arith.andi(b, thread_x, 31, int32)

    def row():
        bat = arith.divui(b, wid, H, int32)
        pos_at = at(POS, bat, 8)
        pos_value = b.ld(pos_at, int64, alignment=8)
        pos_i32 = arith.cast(b, pos_value, int32, src=int64)
        pos = arith.extsi(b, pos_i32, int32, int64)
        pos_offset = arith.muli(b, pos, 256, int64)
        ca = b.gep(CS, pos_offset)
        rope = arith.cmpi(b, ICmp.ULE, lane, 15, int32)
        v4 = float32x4

        def cos_sin():
            lane_masked = arith.andi(b, lane, 7, int32)
            lane_i64 = arith.cast(b, lane_masked, int64)
            lane_offset = arith.muli(b, lane_i64, 16, int64)
            oa = b.gep(ca, lane_offset)
            return b.ld(oa, v4, alignment=16), b.ld(oa, v4, offset=128, alignment=16)

        # All lanes read the same eight vectors to avoid a divergent load.
        csv, snv = cos_sin()
        cs = [vector.extract(b, csv, [i], v4, float32) for i in range(4)]
        sn = [vector.extract(b, snv, [i], v4, float32) for i in range(4)]

        nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)
        bat_offset = arith.muli(b, bat, H, int32)
        head = arith.subi(b, wid, bat_offset, int32)
        bat_offset = arith.muli(b, bat, WS, int32)
        wf_base = arith.addi(b, bat_offset, head, int32)
        wt_at = at(WT, wf_base, 2)
        wt_value = b.ld(wt_at, bfloat16, alignment=2)
        wf = arith.extf(b, wt_value, bfloat16, float32)
        q_at = at(Q, wid, 256)
        lane_i64 = arith.cast(b, lane, int64)
        lane_offset = arith.muli(b, lane_i64, 8, int64)
        qa = b.gep(q_at, lane_offset)
        xs = b.ld(qa, bfloat16x4, alignment=8)
        def compute_y(i):
            xs_element = vector.extract(b, xs, [i], bfloat16x4, bfloat16)
            return arith.extf(b, xs_element, bfloat16, float32)

        y = [compute_y(i) for i in range(4)]
        q, sc, rc = indexer_transform(b, lane, rope, y, cs, sn, round_bf16=False)

        pair_vec = pack_indexer_codes(b, q, rc)
        qf_at = at(QF, wid, 128)
        lane_i64 = arith.cast(b, lane, int64)
        lane_offset = arith.muli(b, lane_i64, 4, int64)
        qf_ptr = b.gep(qf_at, lane_offset)
        b.st(pair_vec, qf_ptr, int16x2, alignment=4)

        def emit_st():
            wf_times_wscale = arith.mulf(b, wf, f(WSCALE), float32)
            sc_product = arith.mulf(b, sc, wf_times_wscale, float32)
            wo_at = at(WO, wid, 4)
            return b.st(sc_product, wo_at, float32, alignment=4)

        b.if_(arith.cmpi(b, ICmp.EQ, lane, 0, int32), emit_st)
    row()
    return name, b.func(name, max_threads=plan.threads)
