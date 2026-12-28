"""aten.embedding kernel (aic/importer/gather.py): out[t, :] = table[ids[t], :], bf16 table [V, K], int64 ids [T].

One or more warps copy a token. Full aligned groups use unrolled 16-byte loads.
Other widths use a bounded loop over complete vector or scalar accesses.
As in the original kernel, callers must supply valid row ids.
"""

from aic.core.codegen.dtypes import bfloat16, index, int64, vector as vector_type
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.nvgpu.generic.embedding_lowering import (
    EmbeddingPlan,
    lookup_width,
    lower_embedding,
)
from aic.core.dialects import arith, memref, vector
from aic.core.dialects.arith import ICmp
from aic.core.codegen.nvgpu.generic.operands import EmbeddingMatch
from aic.core.linalg import Program
from aic.core.codegen.nvgpu.spec import KernelSpec, kernel_symbol
from aic.sched.nvgpu.common.embedding import embedding_schedule


def gen_embedding(
    prog: Program, match: EmbeddingMatch, idx: int | str = 0, *, chip: str | None = None
) -> KernelSpec:
    schedule = embedding_schedule(match.problem, lookup_width(match), chip)
    plan = lower_embedding(match, schedule)
    return emit_embedding(prog, match, idx, plan)


def emit_embedding(
    prog: Program, match: EmbeddingMatch, idx: int | str, plan: EmbeddingPlan
) -> KernelSpec:
    ids, table, out = match.arrays
    tokens, reps = plan.problem.tokens, plan.problem.copies
    lanes, width = plan.lanes, plan.schedule.width
    ty = vector_type(width, bfloat16) if width > 1 else bfloat16
    b = KernelBuilder([a.mr() for a in (ids, table, out)])
    m_ids, m_table, m_out = zip(b.args, b.arg_types, strict=True)
    block_x = b.block_x_index()
    thread_x = b.thread_x_index()
    lane = arith.remui(b, thread_x, lanes, index)
    row_in_block = arith.divui(b, thread_x, lanes, index)
    block_x_offset = arith.muli(b, block_x, plan.schedule.rows_per_block, index)
    tok = arith.addi(b, block_x_offset, row_in_block, index)

    def copy_row():
        row = arith.cast(b, memref.load(b, m_ids, [tok]), index, src=int64)

        def load(col):
            if width == 1:
                return memref.load(b, m_table, [row, col])
            return vector.load(b, m_table, [row, col], ty, alignment=plan.alignment)

        def store(col, value):
            for r in range(max(reps, 1)):
                pos = [tok, b.index(r), col] if reps else [tok, col]
                if width == 1:
                    memref.store(b, value, m_out, pos)
                else:
                    vector.store(b, value, m_out, pos, ty, alignment=plan.alignment)

        if plan.unroll:
            # Issue all loads before the stores on the original fast path.
            start = arith.muli(b, lane, width, index)
            columns = [arith.addi(b, start, lanes * width * j, index) for j in range(plan.unroll)]
            values = [(col, load(col)) for col in columns]
            for col, value in values:
                store(col, value)
            return

        def copy_chunk(chunk):
            col = arith.muli(b, chunk, width, index) if width > 1 else chunk
            store(col, load(col))

        # A lane past the final chunk executes zero iterations.
        b.for_(lane, b.index(plan.chunks), b.index(lanes), copy_chunk)

    b.if_(arith.cmpi(b, ICmp.ULT, tok, tokens, index), copy_row)
    name = f"{kernel_symbol(idx)}_embedding"
    if reps:
        name += f"_mhc_expand{reps}"
    spec = KernelSpec(name, b.func(name), [ids, table, out], plan.grid, plan.block, prog.stmts[0])
    spec.input_alignment = {table.ssa: plan.alignment}
    return spec
