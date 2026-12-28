"""sm_100 FP8 GEMM for tiny shapes on the legacy tensor core path: C[M,N] (bf16) = A[M,K] (e4m3) @ B[N,K]^T (e4m3), fp32 accumulate, with
`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` (measured on B200: 4.9 cycles per instruction per warp, 7500 FLOP/clk/SM with 8 warps).

One warp owns a 16x16 or 16x8 output tile. Each four-lane group loads one row
of a K tile (64 or 128 bytes). A and B use the same K permutation. Signal
dependent grids after loading fragments, and wait before reading inputs.

scaled: False, "tensor" (out = c * (scale_a * scale_b), two f32 scalars) or "row" (out = (c * scale_a[m]) * scale_b[n], f32 [M,1] and [1,N]).
M and N must be multiples of 16, K a multiple of 64 and at most 512 (the K loop is unrolled). Requires chip sm_100a (any sm_89 or newer chip has the
instruction, the PTX version is the same as for the tcgen05 kernels).
"""

from aic.core.codegen.dtypes import F32X4_STRUCT, GLOBAL_PTR, float32, float32x2, int32, int64, vector as vector_type
from aic.core.codegen.nvgpu.common.intrinsics import bf16x2
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.nvgpu.common.memory import byte_offset
from aic.core.codegen.nvgpu.matmul.common.fp8 import validate_fp8_tile
from aic.core.dialects import arith, llvm, nvvm, vector


def gen_fp8_gemm_mma(M, N, K, name="fp8_mma_gemm", scaled=False, *, tile=(16, 16, 64)):
    validate_fp8_tile(0, 0, tile, (M, N, K), scaled)
    _, bn, bk = tile
    lane_bytes = bk // 4
    words = lane_bytes // 4
    fragments = range(bn // 8)
    b = KernelBuilder([GLOBAL_PTR] * (5 if scaled else 3))
    lhs, rhs, dest = b.args[:3]
    lane = b.read_thread_x()
    group = arith.shrui(b, lane, 2, int32)
    part = arith.andi(b, lane, 3, int32)
    row = arith.addi(b, arith.muli(b, b.read_block_y(), 16, int32), group, int32)
    col = arith.muli(b, b.read_block_x(), bn, int32)
    chunk = byte_offset(b, part, lane_bytes)

    def base(ptr, index):
        return b.gep(ptr, arith.addi(b, byte_offset(b, index, K), chunk, int64))

    ra = base(lhs, row)
    rb = base(rhs, arith.addi(b, col, group, int32))
    word_vector = vector_type(words, int32)

    def load_fragment(ptr, offset):
        packed = b.ld(ptr, word_vector, offset=offset, alignment=lane_bytes)
        return [vector.extract(b, packed, [j], word_vector, int32) for j in range(words)]

    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)
    if scaled == "tensor":
        scale = arith.mulf(b, b.ld(b.args[3], float32, alignment=4), b.ld(b.args[4], float32, alignment=4))

    tiles = []
    for offset in range(0, K, bk):
        x = load_fragment(ra, offset)
        y = load_fragment(ra, offset + 8 * K)
        z = [load_fragment(rb, offset + 8 * K * nt) for nt in fragments]
        for j in range(0, words, 2):
            tiles.append(([x[j], y[j], x[j + 1], y[j + 1]], [v[j:j + 2] for v in z]))
    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)
    acc = [[b.f32(0.0)] * 4 for _ in fragments]
    for a, weights in tiles:
        for nt in fragments:
            result = nvvm.mma_sync(
                b, a, weights[nt], acc[nt], int32, int32, float32, F32X4_STRUCT,
                (16, 8, 32), nvvm.MMALayout.ROW, nvvm.MMALayout.COL,
                a_ptx_type=nvvm.MMATypes.E4M3, b_ptx_type=nvvm.MMATypes.E4M3,
            )
            acc[nt] = [llvm.extractvalue(b, result, [j], F32X4_STRUCT) for j in range(4)]

    if scaled == "row":
        ptr = b.gep(b.args[3], byte_offset(b, row, 4))
        row_scales = [b.ld(ptr, float32, offset=h * 32, alignment=4) for h in range(2)]
    pair = arith.addi(b, col, arith.muli(b, part, 2, int32), int32)
    output = b.gep(dest, arith.addi(b, byte_offset(b, row, N * 2), byte_offset(b, pair, 2), int64))
    for nt in fragments:
        if scaled == "row":
            ptr = b.gep(b.args[4], byte_offset(b, pair, 4))
            values = b.ld(ptr, float32x2, offset=nt * 32, alignment=8)
            cols = [vector.extract(b, values, [j], float32x2, float32) for j in range(2)]
        for half in range(2):
            values = acc[nt][2 * half:2 * half + 2]
            if scaled == "tensor":
                values = [arith.mulf(b, v, scale) for v in values]
            elif scaled == "row":
                values = [arith.mulf(b, arith.mulf(b, v, row_scales[half]), cols[j]) for j, v in enumerate(values)]
            b.st(bf16x2(b, values[1], values[0]), output, int32, offset=16 * (half * N + nt), alignment=4)
    return name, b.func(name, max_threads=32), (N // bn, M // 16, 1), (32, 1, 1), 0
