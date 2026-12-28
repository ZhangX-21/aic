"""Blackwell FP32 register updates for the shared SIMT GEMM pipeline."""

from aic.core.codegen.dtypes import float32, float32x2, int64
from aic.core.codegen.packing import pack_pair
from aic.core.dialects import llvm, memref, vector


def emit_f32x2_row_fma(b, acc, av, bv):
    """Fuse two independent rows at the same K, broadcasting each B value across both lanes."""
    rows = [pack_pair(b, (lo, hi), float32x2) for lo, hi in zip(av[::2], av[1::2], strict=True)]
    cols = [pack_pair(b, (value, value), float32x2) for value in bv]
    stride = len(cols)
    for i, x in enumerate(rows):
        for j, y in enumerate(cols):
            offset = 2 * i * stride + j
            indices = (b.index(offset), b.index(offset + stride))
            z = pack_pair(b, [memref.load(b, acc, [pos]) for pos in indices], float32x2)
            # LLVM scalarizes vector FMA when the accumulator lanes are stored separately.
            result = llvm.inline_asm(b, "fma.rn.f32x2 $0, $1, $2, $3;", "=l,l,l,l",
                                     [x, y, z], [int64] * 3, int64)
            pair = llvm.bitcast(b, result, int64, float32x2)
            for lane, pos in enumerate(indices):
                memref.store(b, vector.extract(b, pair, [lane], float32x2, float32), acc, [pos])
