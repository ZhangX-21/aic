"""Vectorize mHC Post along hidden columns, preserving TileLang rounding."""
from dataclasses import dataclass

from aic.core.codegen.dtypes import bfloat16, float32, index, int32, int32x4, vector as vector_type
from aic.core.codegen.layout import strides
from aic.core.codegen.nvgpu.common.constraints import require_flags, require_integers
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.dialects import arith, memref, nvvm, vector
from aic.core.dialects.arith import ICmp
from aic.problems.mhc.post import MhcPostProblem
from aic.core.errors import PolyUnsupported
from aic.sched.nvgpu.sm100.mhc.post import MhcPostSchedule, mhc_post_schedule

BF16_ROW = vector_type(8, bfloat16)


@dataclass(frozen=True)
class MhcPostPlan:
    problem: MhcPostProblem
    schedule: MhcPostSchedule
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    has_tail: bool


def lower_mhc_post(problem, schedule, arrays):
    x, res, _, _, out = arrays
    n, h = problem.tokens, problem.hidden
    require_integers(n, h, problem.streams, schedule.threads)
    require_flags(schedule.pdl)
    if not 1 <= n <= 65535 or not 1 <= problem.streams <= 8 or h <= 0 or h % 8:
        raise PolyUnsupported("invalid mhc_post dimensions")
    if not 1 <= schedule.threads <= 1024:
        raise PolyUnsupported("invalid mhc_post threads per block")
    xs = strides(x)
    rs = strides(res)
    os_ = strides(out)
    if (xs[-1] != 1 or rs[-1] != 1 or os_[-1] != 1 or xs[0] % 8 or rs[0] % 8 or rs[1] % 8 or os_[0] % 8 or os_[1] % 8
            or min(a.align for a in (x, res, out)) < 16):
        raise PolyUnsupported("mhc_post needs unit-stride rows with 16-byte aligned row starts")
    span = schedule.threads * 8
    blocks = -(-h // span)
    if blocks > 2147483647:
        raise PolyUnsupported("mhc_post column grid exceeds CUDA limits")
    return MhcPostPlan(problem, schedule, (blocks, n, 1), (schedule.threads, 1, 1), h % span != 0)


def gen_mhc_post(prog, operands, idx=0, *, chip=None):
    arrays = list(operands)
    _, residual, _, _, _ = arrays
    problem = MhcPostProblem(*residual.shape)
    plan = lower_mhc_post(problem, mhc_post_schedule(problem, chip), arrays)
    return emit_mhc_post(prog, arrays, idx, plan)


def _load_row(b, source, indices):
    """Widen each packed pair exactly, including subnormal values."""
    row = vector.load(b, source, indices, BF16_ROW, alignment=16)
    packed = vector.bitcast(b, row, BF16_ROW, int32x4)
    values = []
    for pair in range(4):
        bits = vector.extract(b, packed, [pair], int32x4, int32)
        low = arith.shli(b, bits, 16, int32)
        high = arith.andi(b, bits, -65536, int32)
        values.extend(arith.bitcast(b, word, int32, float32) for word in (low, high))
    return values


def emit_mhc_post(prog, arrays, idx, plan):
    from aic.importer.mhc.compute import mix_streams
    from aic.core.codegen.nvgpu.spec import KernelSpec, kernel_symbol

    b = KernelBuilder([a.mr() for a in arrays])
    layer, residual, post, comb, output = zip(b.args, b.arg_types)
    token = b.block_y_index()
    offset = arith.muli(b, b.block_x_index(), plan.schedule.threads, index)
    column = arith.muli(b, arith.addi(b, offset, b.thread_x_index(), index), 8, index)
    streams = [b.index(i) for i in range(plan.problem.streams)]

    def update():
        inputs = _load_row(b, layer, [token, column])
        rows = [_load_row(b, residual, [token, i, column]) for i in streams]
        for dest in streams:
            scale = memref.load(b, post, [token, dest, b.index(0)])
            weights = [memref.load(b, comb, [token, i, dest]) for i in streams]
            result = [mix_streams(b, value, scale, [row[lane] for row in rows], weights)
                      for lane, value in enumerate(inputs)]
            packed = vector.from_elements(b, result, BF16_ROW)
            vector.store(b, packed, output, [token, dest, column], BF16_ROW, alignment=16)

    if plan.schedule.pdl:
        nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)
    if plan.has_tail:
        b.if_(arith.cmpi(b, ICmp.ULT, column, plan.problem.hidden, index), update)
    else:
        update()
    if plan.schedule.pdl:
        nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)
    symbol = kernel_symbol(idx)
    spec = KernelSpec(symbol, b.func(symbol), arrays, plan.grid, plan.block, prog.stmts[0])
    spec.pdl = plan.schedule.pdl
    spec.input_alignment = {a.ssa: 16 if i < 2 else 4 for i, a in enumerate(arrays[:4])}
    return spec
