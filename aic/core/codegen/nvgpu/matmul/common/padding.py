"""Dense temporary matrices for standalone GEMM when row strides are unaligned."""

from dataclasses import dataclass
from math import gcd

from aic.core.codegen.dtypes import float32, index, memref_type
from aic.core.codegen.dtypes import vector as vector_type
from aic.core.dialects import arith, memref, vector
from aic.core.dialects.arith import ICmp
from aic.core.errors import PolyUnsupported

from ...common.constraints import checked_grid, require_flags
from ...common.kernel import KernelBuilder
from ..kernel import MatmulKernel
from ..lowering import checked_matrix_shape


@dataclass(frozen=True)
class RowCopyPlan:
    copies: tuple
    threads: int
    peel_tail: bool
    grid: tuple[int, int, int]

    @classmethod
    def lower(cls, copies, *, peel_tail=False):
        require_flags(peel_tail)
        if (not isinstance(copies, (tuple, list)) or not 1 <= len(copies) <= (1 if peel_tail else 2)
                or any(not isinstance(pair, (tuple, list)) or len(pair) != 2 for pair in copies)):
            raise PolyUnsupported("invalid row copy buffer pairs")
        copies = tuple((checked_matrix_shape(src), checked_matrix_shape(dst)) for src, dst in copies)
        threads = 512 if peel_tail else 256
        blocks = sum(dst[0] for _, dst in copies)
        if peel_tail:
            (k, cols), (rows, width) = copies[0]
            if cols != width + 1 or (rows - k) * width < k:
                raise PolyUnsupported("packed B must hold the prefix and one trailing column")
            blocks = k + (k + threads - 1) // threads
        return cls(copies, threads, peel_tail, checked_grid(blocks))


@dataclass(frozen=True)
class PaddingPlan:
    pack: RowCopyPlan | None
    packed_inputs: tuple[int, ...]
    crop: RowCopyPlan | None
    shapes: tuple
    peel_tail: bool

    @classmethod
    def lower(cls, problem, padded, *, reduce=False, peel_tail=False):
        require_flags(reduce, peel_tail)
        a, b, c = problem.buffer_shapes
        x, y, z = padded.buffer_shapes
        if peel_tail:
            # Read A with its original row stride. Only B needs aligned async copies.
            x = a
            k, _ = checked_matrix_shape(b)
            _, width = checked_matrix_shape(y)
            y = (k + (k + width - 1) // width, width)
        copies = ((a, x), (b, y))
        indices = tuple(i for i, (src, dst) in enumerate(copies) if src != dst)
        pack = RowCopyPlan.lower(tuple(copies[i] for i in indices), peel_tail=peel_tail) if indices else None
        crop = RowCopyPlan.lower(((z, c),)) if c != z and not reduce else None
        return cls(pack, indices, crop, (x, y, z), peel_tail)


def _copy_rows(name, plan):
    """One CTA per row. Combine input copies in a single launch."""
    copies, threads = plan.copies, plan.threads
    sources, targets = zip(*copies)
    b = KernelBuilder([memref_type(shape, float32) for shape in (*sources, *targets)])
    buffers = list(zip(b.args, b.arg_types))
    block = b.block_x_index()
    tid = b.thread_x_index()
    zero = b.f32(0.0)

    def copy(i):
        (rows, cols), (_, width) = copies[i]
        row = block if i == 0 else arith.subi(b, block, targets[0][0], index)
        # Both row strides must preserve alignment, including the last vector.
        lanes = gcd(cols, width, 4)
        ty = vector_type(lanes, float32)
        zeros = vector.from_elements(b, [zero] * lanes, ty)
        span = threads * lanes
        offset = arith.muli(b, tid, lanes, index)
        for start in range(0, width, span):
            col = arith.addi(b, offset, start, index)

            def write():
                def load():
                    return vector.load(b, buffers[i], [row, col], ty, alignment=4 * lanes)

                valid = arith.all_of(b, [
                    arith.cmpi(b, ICmp.ULT, row, rows, index) if rows < targets[i][0] else None,
                    arith.cmpi(b, ICmp.ULT, col, cols, index) if start + span > cols else None,
                ])
                value = b.if_(valid, load, lambda: zeros, [ty]) if valid is not None else load()
                vector.store(b, value, buffers[len(copies) + i], [row, col], ty, alignment=4 * lanes)

            if start + span > width:
                b.if_(arith.cmpi(b, ICmp.ULT, col, width, index), write)
            else:
                write()

    if plan.peel_tail:
        # Pack all K rows, then append the last column contiguously. The
        # product sees only the prefix. The reduction reads both tails.
        k, width = sources[0][0], targets[0][1]

        def gather_column():
            base = arith.muli(b, arith.subi(b, block, k, index), threads, index)
            j = arith.addi(b, base, tid, index)

            def write_tail():
                value = memref.load(b, buffers[0], [j, b.index(width)])
                row = arith.addi(b, arith.divui(b, j, width, index), k, index)
                memref.store(b, value, buffers[1], [row, arith.remui(b, j, width, index)])

            b.if_(arith.cmpi(b, ICmp.ULT, j, k, index), write_tail)

        b.if_(arith.cmpi(b, ICmp.ULT, block, k, index), lambda: copy(0), gather_column)
    elif len(copies) == 2:
        b.if_(arith.cmpi(b, ICmp.ULT, block, targets[0][0], index), lambda: copy(0), lambda: copy(1))
    else:
        copy(0)
    return MatmulKernel(b.func(name), plan.grid, (threads, 1, 1))


def padding_symbols(name, stages):
    """Use the same stage names for validation, emission and binding."""
    return (name + "_pack" if stages.pack else None,
            name + "_crop" if stages.crop else None)


@dataclass(frozen=True)
class Padding:
    pack: MatmulKernel | None
    packed_inputs: tuple[int, ...]
    crop: MatmulKernel | None
    shapes: tuple
    peel_tail: bool = False

    @classmethod
    def emit(cls, name, plan):
        pack_name, crop_name = padding_symbols(name, plan)
        pack = _copy_rows(pack_name, plan.pack) if plan.pack else None
        crop = _copy_rows(crop_name, plan.crop) if plan.crop else None
        return cls(pack, plan.packed_inputs, crop, plan.shapes, plan.peel_tail)

    def functions(self):
        return [k.text for k in (self.pack, self.crop) if k]
