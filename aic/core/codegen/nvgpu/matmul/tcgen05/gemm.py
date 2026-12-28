"""SM100 single-CTA and persistent TF32 GEMM with TMA conversion and row-major input matrices."""

from aic.core.codegen.dtypes import float32, index, int32
from aic.core.codegen.packing import as_float
from aic.core.dialects import arith
from aic.core.errors import PolyUnsupported
from aic.sched.nvgpu.common.schedule import SingleCtaSchedule

from ..common.access import validate_product_views
from ..kernel import MatmulKernel
from .persistent import emit_persistent_tf32
from .plan import Tcgen05Plan
from .tensor_map import TensorMaps


def emit(plan, name, *, accumulate=False, epilogue=None, arrays=(), batch=None, partial_count=1):
    if not isinstance(plan, Tcgen05Plan):
        raise PolyUnsupported("tcgen05 requires a lowered SM100 plan")
    p, schedule = plan.problem, plan.schedule
    bn = schedule.block_n
    if type(partial_count) is not int or partial_count != schedule.parts:
        raise PolyUnsupported("output plane count must match the lowered schedule")
    if arrays or epilogue is not None:
        validate_product_views(p, arrays, epilogue, parts=partial_count)
    if (accumulate or batch is not None
            or (epilogue is not None and p.n < bn)
            or any(a.align < 16 or not a.plain_f32() for a in arrays[:3])):
        raise PolyUnsupported("TF32 TMA requires aligned dense matrices and complete epilogue tiles")
    if isinstance(schedule, SingleCtaSchedule):
        from .single_cta import emit_single_cta_tf32_gemm

        if epilogue is not None:
            if schedule.elect_lane or partial_count != 1 or p.m % 128 or p.n % bn or not arrays:
                raise PolyUnsupported("single-CTA writeback requires complete, unsplit tiles")
        elif arrays and partial_count == 1:
            raise PolyUnsupported("single-CTA TF32 requires a standalone product or fused writeback")
        kernel = emit_single_cta_tf32_gemm(
            plan, name, stage_tf32_output_chunk,
            arrays=arrays if epilogue is not None else (), writeback=epilogue)
        return MatmulKernel(*kernel, tensor_maps=TensorMaps(p.m, p.n, p.k, bn, partial_count, schedule.paired_cta, schedule.block_m))

    _, text, grid, block, smem = emit_persistent_tf32(plan, name, stage_tf32_output_chunk, arrays, epilogue)
    return MatmulKernel(text, grid, block, smem, tensor_maps=TensorMaps(p.m, p.n, p.k, bn // 2))


def stage_tf32_output_chunk(b, writer, words, buffer, row, first_row, first_col, offset):
    """Stage one 128-byte swizzled row, optionally applying the fused pointwise statement."""
    if writer:
        values = []
        r = arith.addi(b, first_row, row, index)
        for i in range(0, 32, writer.width):
            col = offset + i
            lanes = [as_float(b, w) for w in words[i:i + writer.width]]
            result = writer.transform(lanes, (r, arith.addi(b, first_col, col, index)), (0, col), (None, None))
            values.extend(arith.bitcast(b, v, float32, int32) for v in result)
        words = values
    base = arith.addi(b, buffer, arith.muli(b, row, 128, index), index)
    shift = arith.andi(b, row, 7, index)
    for i in range(8):
        dst = arith.addi(b, base, arith.muli(b, arith.xori(b, shift, i, index), 16, index), index)
        b.store_words(arith.cast(b, dst, int32), words[i * 4:i * 4 + 4], shared=True)
