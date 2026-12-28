"""Bind SM100 register and tensor-memory tiles to their physical storage."""

from dataclasses import dataclass

from aic.core.codegen.nvgpu.common.constraints import require_flags, require_integers
from aic.core.codegen.nvgpu.sm100.tcgen05_gemm_ops import SWIZZLED_TILE_ALIGNMENT
from aic.core.errors import PolyUnsupported
from aic.sched.nvgpu.sm100.matmul.persistent import plan_waves
from aic.sched.nvgpu.target import B200

BM = 128
BKB = 128


@dataclass(frozen=True)
class PairStorage:
    """The persistent FP8 and TF32 kernels share a 128-byte row layout."""

    a_bytes: int
    b_bytes: int
    stage_bytes: int
    tiles_bytes: int
    nsb: int
    sfw: int
    acc_stages: int
    nsg: int
    sf_smem: int
    tmem_cols: int
    nbar: int
    bar_bytes: int
    c_bytes: int
    smem: int


def pair_storage(BN, stages, blk):
    require_integers(BN, stages)
    require_flags(blk)
    if BN % 32 or not 64 <= BN <= 256 or (blk and BN not in (64, 128, 256)) or stages < 2:
        raise PolyUnsupported("invalid CTA pair width or pipeline depth")
    BNH = BN // 2
    a_bytes = BM * BKB
    b_bytes = BNH * BKB
    stage_bytes = a_bytes + b_bytes
    tiles_bytes = stages * stage_bytes
    # tensor memory: ACC accumulator stages of BN columns, then one scale factor slot per group of 4 k-blocks: SFA 4 columns (column c holds the 32
    # rows 32c..32c+31 of the CTA's 128 rows, one 32 bit word per row, the four bytes are the scales of the four k-blocks, picked by sf_id), SFB
    # BN / 32 columns. Every CTA of the pair copies both from shared memory with tcgen05.cp (32x128b.warpx4 replicates into all lane quadrants)
    nsb = -(-BN // 128)          # SFB copies of 4 columns: one scale per 128 columns, a BN of 64 uses the first 2 columns of one copy
    sfw = 4 + 4 * nsb
    acc_stages = 2
    if blk and 2 * BN + 8 * sfw > B200.tmem_columns:        # at least 8 scale factor slots
        acc_stages = 1
    nsg = min(8, (B200.tmem_columns - acc_stages * BN) // sfw) if blk else 0
    if blk and nsg < 4:
        raise PolyUnsupported("block scaling: accumulator and scale factors do not fit into 512 tensor memory columns")
    sf_smem = 512 * (1 + nsb)                 # per group slot: SFA words of 128 rows, SFB words of the 128 column blocks of the tile (each in 4 columns)
    tmem_cols = B200.tmem_columns if blk else max(32, 1 << (2 * BN - 1).bit_length())        # a power of two
    # barriers: full, empty, tfull, tempty, then for block scaling SFFULL (both CTAs' scale copies done, count 2), SFEMPTY (producer: the MMAs that
    # used the slot are done), SFLD (scale words landed in shared memory)
    nbar = 2 * stages + 2 * acc_stages + (4 * nsg if blk else 0)
    bar_bytes = 8 * nbar
    c_bytes = 2 * 16384        # two staging tiles of the TMA store epilogue: 128 rows x 64 columns of bf16, 128 B swizzle
    smem = tiles_bytes + c_bytes + SWIZZLED_TILE_ALIGNMENT + bar_bytes + 16 + (128 + nsg * sf_smem if blk else 0)
    if tmem_cols > B200.tmem_columns or smem > B200.shared_per_block:
        raise PolyUnsupported(f"CTA pair exceeds SM100 limits: {tmem_cols} TMEM columns, {smem} shared bytes")
    return PairStorage(a_bytes, b_bytes, stage_bytes, tiles_bytes, nsb, sfw, acc_stages, nsg,
                       sf_smem, tmem_cols, nbar, bar_bytes, c_bytes, smem)


def persistent_layout(m, n, k, bn, stages, pairs, *, tf32=False, block=False, multicast=False):
    """Resolve a CTA pair's storage and work distribution before constructing IR."""
    if any(type(v) is not int or v <= 0 for v in (m, n, k, bn, stages, pairs)):
        raise PolyUnsupported("persistent GEMM requires positive integer dimensions and pair count")
    storage = pair_storage(bn, stages, block)
    bk = 32 if tf32 else BKB
    if block and k % (4 * BKB):
        raise PolyUnsupported("block scaling needs K % 512 == 0")
    if m % (2 * BM) or n % 32 or k % bk:
        raise PolyUnsupported(f"2-CTA GEMM needs M % 256 == 0, N % 32 == 0, K % {bk} == 0")
    rows = m // (2 * BM)
    total = rows * -(-n // bn)
    if multicast and (not tf32 or rows % 2 or pairs % 2 or pairs > total):
        raise PolyUnsupported("B multicast needs two complete TF32 CTA pairs per cluster")
    return storage, plan_waves(total, pairs, bn, multicast=multicast)


def single_storage(bn, stages):
    require_integers(bn, stages)
    if bn not in (32, 64, 128, 256) or not 2 <= stages <= 9:
        raise PolyUnsupported("invalid FP8 CTA tile or pipeline depth")
    scratch = (BM + bn) * BKB * stages
    smem = scratch + SWIZZLED_TILE_ALIGNMENT + 8 * (stages + 1) + 16
    if smem > B200.shared_per_block:
        raise PolyUnsupported(f"FP8 CTA needs {smem} shared bytes")
    return scratch, smem
