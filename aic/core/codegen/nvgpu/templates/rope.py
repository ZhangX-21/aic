"""GPT-J rotation, preserving the library rounding points."""

from aic.core.codegen.dtypes import (
    bfloat16,
    bfloat16x2,
    float32,
    float32x2,
    index,
    int32,
    vector as vector_type,
)
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.nvgpu.generic.rope_lowering import lower_rope
from aic.core.codegen.packing import bf16_halves, words
from aic.core.dialects import arith, gpu, llvm, math, memref, vector
from aic.core.dialects.arith import ICmp
from aic.core.rope import rotate_components
from aic.core.codegen.nvgpu.generic.operands import RopeMatch
from aic.sched.nvgpu.common.rope import rope_warps


def rotate_word(b, word, frequency, *, inverse):
    real, imag = bf16_halves(b, word)
    cosine, sine = (vector.extract(b, frequency, [i], float32x2, float32) for i in range(2))
    x, y = rotate_components(b, real, imag, cosine, sine, inverse=inverse)
    return vector.from_elements(
        b, [arith.truncf(b, v, float32, bfloat16) for v in (x, y)], bfloat16x2
    )


def gen_rope(prog, match: RopeMatch, idx=0):
    from aic.core.codegen.nvgpu.spec import KernelSpec, kernel_symbol

    problem = match.problem
    plan = lower_rope(match, rope_warps(problem))
    arrays = [match.source, match.frequencies, match.positions, match.output]
    b = KernelBuilder([a.mr() for a in arrays])
    source, frequencies, positions, output = zip(b.args, b.arg_types, strict=True)
    tx = b.thread_x_index()
    row = arith.addi(
        b, arith.muli(b, b.block_x_index(), plan.warps, index), arith.divui(b, tx, 32, index), index
    )

    def rotate():
        token = arith.divui(b, row, problem.heads, index)
        head = arith.remui(b, row, problem.heads, index)
        lane = arith.remui(b, tx, 32, index)
        column = arith.muli(b, lane, 2, index)
        coords = [token, head, column]
        pos = arith.index_cast(b, memref.load(b, positions, [token]), problem.position_type, index)
        frequency = vector.load(b, frequencies, [pos, column], float32x2, alignment=8)
        if problem.norm_eps is not None:
            word = normalize_head(b, source, output, token, head, lane, problem.norm_eps)
            coords[-1] = arith.addi(b, column, problem.columns - 64, index)
        else:
            pair = vector.load(b, source, coords, bfloat16x2, alignment=4)
            word = llvm.bitcast(b, pair, bfloat16x2, int32)
        rotated = rotate_word(b, word, frequency, inverse=problem.inverse)
        vector.store(
            b,
            rotated,
            output,
            coords,
            bfloat16x2,
            alignment=4,
        )

    if problem.rows % plan.warps:
        b.if_(arith.cmpi(b, ICmp.ULT, row, problem.rows, index), rotate)
    else:
        rotate()
    direction = "inverse" if problem.inverse else "forward"
    name = f"{kernel_symbol(idx)}_q_norm_rope" if problem.norm_eps is not None else f"{kernel_symbol(idx)}_rope_{direction}"
    spec = KernelSpec(name, b.func(name), arrays, plan.grid, plan.block, prog.stmts[-1])
    spec.input_alignment = {match.source.ssa: plan.alignment}
    return spec


def normalize_head(b, source, output, token, head, lane, eps):
    """Normalize 512 columns, returning the rounded pair for this lane's rotation."""
    wide = vector_type(8, bfloat16)
    first = arith.muli(b, lane, 8, index)
    columns = (first, arith.addi(b, first, 256, index))
    vectors = [vector.load(b, source, [token, head, col], wide, alignment=16) for col in columns]
    values = [
        [
            arith.extf(b, vector.extract(b, v, [i], wide, bfloat16), bfloat16, float32)
            for i in range(8)
        ]
        for v in vectors
    ]
    total = b.f32(0.0)
    for group in values:
        for value in group:
            total = math.fma(b, value, value, total)
    for offset in (16, 8, 4, 2, 1):
        peer, _ = gpu.shuffle(b, gpu.ShuffleMode.XOR, total, b.i32(offset), b.i32(32), float32)
        total = arith.addf(b, total, peer)
    mean = arith.mulf(b, total, b.f32(1.0 / 512))
    scale = math.rsqrt(b, arith.addf(b, mean, b.f32(eps)))
    normalized = [
        vector.from_elements(
            b, [arith.truncf(b, arith.mulf(b, v, scale), float32, bfloat16) for v in group], wide
        )
        for group in values
    ]

    def store(i):
        vector.store(b, normalized[i], output, [token, head, columns[i]], wide, alignment=16)

    store(0)
    b.if_(arith.cmpi(b, ICmp.ULT, lane, 24, index), lambda: store(1))

    # Lanes 24..31 own the rounded suffix. All lanes participate in each
    # shuffle, then select their pair from the four words of the owner.
    packed = vector.bitcast(b, normalized[1], wide, vector_type(4, int32))
    owner = arith.cast(b, arith.addi(b, arith.divui(b, lane, 4), 24), int32)
    which = arith.remui(b, lane, 4)
    pairs = [
        gpu.shuffle(b, gpu.ShuffleMode.IDX, src, owner, b.i32(32), int32)[0]
        for src in words(b, packed)
    ]
    word = pairs[0]
    for i, pair in enumerate(pairs[1:], 1):
        word = arith.select(b, arith.cmpi(b, ICmp.EQ, which, i), pair, word, int32)
    return word
