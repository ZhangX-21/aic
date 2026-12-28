"""Independent CTA partitions write disjoint planes for a deterministic final sum."""

from dataclasses import replace

from aic.core.codegen.dtypes import float32, index, memref_type
from aic.core.codegen.dtypes import vector as vector_type
from aic.core.dialects import arith, gpu, memref, vector
from aic.core.dialects.arith import ICmp
from aic.core.linalg import Array
from aic.core.errors import PolyUnsupported

from ...common.constraints import checked_grid
from ...common.kernel import KernelBuilder
from ..kernel import MatmulKernel
from ..lowering import SplitReductionPlan, validate_workspace_parts
from .access import validate_product_views, validate_writeback


def partition_problem(problem, parts):
    """SIMT and mma.sync use per-partition K. TMA descriptors retain the full extent."""
    validate_workspace_parts(parts)
    if parts == 1:
        return problem
    if problem.k % parts:
        raise PolyUnsupported("workspace partitions must divide K")
    return replace(problem, k=problem.k // parts)


def validate_partition_binding(plan, partial_count, arrays, accumulate, batch, epilogue, *,
                               absolute_k=False, peel_tail=False, dense=False, vector_inputs=False):
    """Check the workspace ABI before constructing a SIMT or MMA product."""
    expected = plan.schedule.parts if plan.schedule else 1
    if type(partial_count) is not int or partial_count != expected:
        raise PolyUnsupported("output plane count must match the lowered schedule")
    if vector_inputs and any(type(getattr(a, "align", None)) is not int or a.align < 16 for a in arrays[:2]):
        raise PolyUnsupported("GEMM vector loads require aligned inputs")
    if partial_count == 1:
        if arrays or epilogue is not None:
            validate_product_views(plan.problem, arrays, epilogue, batch=batch, dense=dense, vector_inputs=vector_inputs)
        return
    if (len(arrays) != 3 or accumulate or batch is not None or epilogue is not None
            or plan.geometry.layout.swap_ab or plan.geometry.distribution.split_k != 1):
        raise PolyUnsupported("partial sums require a standalone zero-initialized GEMM with workspace buffers")

    m, n, k = plan.geometry.compute_shape
    if not absolute_k:
        k *= partial_count
    a, b, c = arrays
    if (not all(isinstance(array, Array) and array.plain_f32() for array in arrays)
            or tuple(b.shape) != (k, n)
            or tuple(c.shape) != (partial_count * m, n)):
        raise PolyUnsupported("partition buffers must match the dense workspace layout")
    validate_writeback(c, (a, b))
    if peel_tail:
        if len(a.shape) != 2 or not 0 < a.shape[0] <= m or not 0 < a.shape[1] - k <= 3:
            raise PolyUnsupported("invalid peeled A extent")
    elif tuple(a.shape) != (m, k):
        raise PolyUnsupported("invalid partitioned A extent")


def partition_views(b, buffers, m, n, k, parts, *, a_shape=None, absolute_k=False):
    """Absolute K keeps both input views intact. Each CTA writes its own output plane."""
    z = b.block_z_index()

    def view(src, step, rows, cols, stride):
        ty = memref_type((rows, cols), float32, strides=(stride, 1), offset="?")
        value = memref.reinterpret_cast(b, src, arith.muli(b, z, step, index), [rows, cols], [stride, 1], ty)
        return value, ty

    a, w, out = buffers
    if absolute_k:
        return a, w, view(out, m * n, m, n, n)
    rows, stride = a_shape or (m, k * parts)
    return view(a, k, rows, k, stride), view(w, k * n, k, n, n), view(out, m * n, m, n, n)


def validate_split_epilogue(epilogue, shape):
    """Standalone reduction uses a flat output and dense inputs supplied by its caller."""
    validate_writeback(epilogue.output, epilogue.extras)
    if not all(a.plain_f32() for a in (epilogue.output, *epilogue.extras)):
        raise PolyUnsupported("split-K epilogue requires dense FP32 operands")
    epilogue.validate_binding(shape)


def reduce_partitions(name, plan: SplitReductionPlan, *, epilogue=None):
    """Tree sum directly into the logical output, skipping any padded rows and columns."""
    rows, stride = plan.shape
    m, n = plan.output_shape
    length = rows * stride
    parts, width, threads = plan.parts, plan.width, plan.threads
    args = [memref_type(length * parts, float32), memref_type(m * n, float32)]
    if epilogue is not None:
        validate_split_epilogue(epilogue, plan.output_shape)
        args.extend(array.mr() for array in epilogue.extras)
    b = KernelBuilder(args)
    src, dst, *extra = zip(b.args, b.arg_types)
    if epilogue is not None:
        buffers = {array.name: arg for array, arg in zip(epilogue.extras, extra, strict=True)}
        writer = epilogue.bind(b, buffers, width)
    ty = vector_type(width, float32)
    off = arith.muli(b, arith.addi(b, arith.muli(b, b.block_x_index(), threads, index), b.thread_x_index(), index), width, index)

    def reduce_vector():
        pos = off
        if stride != n:
            pos = arith.addi(b, off, arith.muli(b, arith.divui(b, off, n, index), stride - n, index), index)
        values = [vector.load(b, src, [arith.addi(b, pos, i * length, index)], ty, alignment=4 * width) for i in range(parts)]
        while len(values) > 1:
            carry = values[-1:] if len(values) % 2 else []
            values = [arith.addf(b, x, y, ty) for x, y in zip(values[::2], values[1::2])] + carry
        value = values[0]
        if epilogue is not None:
            # Only the final sum owns the post-ops. Each vector stays within one row.
            indices = [arith.divui(b, off, n, index), arith.remui(b, off, n, index)]
            lanes = [vector.extract(b, value, [i], ty, float32) for i in range(width)]
            result = writer.transform(lanes, indices, (0, 0), (None, None))
            value = vector.from_elements(b, result, ty)
        vector.store(b, value, dst, [off], ty, alignment=4 * width)

    span = width * threads
    if m * n % span:
        b.if_(arith.cmpi(b, ICmp.ULT, off, m * n, index), reduce_vector)
    else:
        reduce_vector()
    return MatmulKernel(b.func(name), plan.grid, (threads, 1, 1))


def reduce_peeled(name, logical, physical, parts, packed_b_shape):
    """Reduce seven or eight planes, finish K from the original inputs and compute one extra column."""
    m, n, k = logical.m, logical.n, logical.k
    depth, width = physical.k, physical.n
    if (parts not in (7, 8) or physical.m < m or width <= 0 or width % 256 or n != width + 1
            or depth <= 0 or not 0 < k - depth <= 3):
        raise PolyUnsupported("unsupported peeled split-K dimensions")
    column_blocks = (m + 3) // 4
    grid = checked_grid(m * width // 256 + column_blocks)
    shapes = ((parts, physical.m, width), (m, n), (m, k), packed_b_shape)
    b = KernelBuilder([memref_type(shape, float32) for shape in shapes])
    planes, out, a, w = zip(b.args, b.arg_types)
    tid = b.thread_x_index()
    block = b.block_x_index()
    # Four warps per CTA. The workspace and packed B guarantee aligned pairs.
    pair = vector_type(2, float32)

    def finish_planes():
        off = arith.muli(b, arith.subi(b, block, column_blocks, index), 256, index)
        r = arith.divui(b, off, width, index)
        j = arith.addi(b, arith.remui(b, off, width, index), arith.muli(b, tid, 2, index), index)
        vals = [vector.load(b, planes, [b.index(i), r, j], pair, alignment=8) for i in range(parts)]
        while len(vals) > 1:
            carry = vals[-1:] if len(vals) % 2 else []
            vals = [arith.addf(b, x, y, pair) for x, y in zip(vals[::2], vals[1::2])] + carry
        acc = vals[0]
        for i in range(depth, k):
            av = vector.broadcast(b, memref.load(b, a, [r, b.index(i)]), float32, pair)
            bv = vector.load(b, w, [b.index(i), j], pair, alignment=8)
            acc = arith.addf(
                b,
                acc,
                arith.mulf(b, av, bv, pair, fastmath=arith.FastMathFlags.CONTRACT),
                pair,
                fastmath=arith.FastMathFlags.CONTRACT,
            )
        vector.store(b, acc, out, [r, j], pair, alignment=4)

    # Schedule the longer column dot products first, one warp per row.
    def last_column():
        lane = arith.remui(b, tid, 32, index)
        r = arith.addi(b, arith.muli(b, block, 4, index), arith.divui(b, tid, 32, index), index)

        def warp():
            col = b.index(width)
            acc = b.f32(0.0)
            for i in range(0, k, 32):
                u = arith.addi(b, lane, i, index)

                def load():
                    # A warp never crosses a packed row (width is a multiple of 256).
                    pos = [b.index(k + i // width), arith.remui(b, u, width, index)]
                    return arith.mulf(b, memref.load(b, a, [r, u]), memref.load(b, w, pos), float32)

                prod = (
                    load()
                    if i + 32 <= k
                    else b.if_(arith.cmpi(b, ICmp.ULT, u, k, index), load, lambda: b.f32(0.0), [float32])
                )
                acc = arith.addf(b, acc, prod, float32)
            for off in (16, 8, 4, 2, 1):
                acc = arith.addf(
                    b, acc, gpu.shuffle(b, gpu.ShuffleMode.XOR, acc, b.i32(off), b.i32(32), float32)[0], float32
                )
            b.if_(arith.cmpi(b, ICmp.EQ, lane, 0, index), lambda: memref.store(b, acc, out, [r, col]))

        b.if_(arith.cmpi(b, ICmp.ULT, r, m, index), warp)

    b.if_(arith.cmpi(b, ICmp.ULT, block, column_blocks, index), last_column, finish_planes)
    return MatmulKernel(b.func(name), grid, (128, 1, 1))
