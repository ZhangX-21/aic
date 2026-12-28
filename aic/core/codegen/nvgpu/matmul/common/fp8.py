"""FP8 shape and scale contracts shared by warp and CTA products."""
from aic.core.codegen.nvgpu.common.constraints import require_integers
from aic.core.errors import PolyUnsupported


def validate_fp8_tile(group, stages, tile, shape, scaled):
    if not isinstance(tile, tuple) or len(tile) != 3:
        raise PolyUnsupported("FP8 requires a three-dimensional block tile")
    bm, bn, bk = tile
    require_integers(group, stages, bm, bn, bk)
    block = scaled == "block"
    if scaled is not False and scaled not in ("tensor", "row", "block"):
        raise PolyUnsupported("invalid scaling for FP8 implementation")
    if block and group != 2:
        raise PolyUnsupported("FP8 warp and single-CTA kernels support only tensor or row scaling")
    if group == 0:
        if stages != 0 or tile not in ((16, 16, 64), (16, 8, 128)):
            raise PolyUnsupported("invalid FP8 register tile")
    elif group not in (1, 2) or bm != 128 * group or bk != 128 or bn <= 0 or stages <= 0:
        raise PolyUnsupported("invalid FP8 CTA group or block tile")
    if shape is None:
        return
    if len(shape) != 3:
        raise PolyUnsupported("FP8 requires M, N and K")
    require_integers(*shape)
    m, n, k = shape
    n_align = 16 if group == 0 else bn if group == 1 else 128 if block else 32
    if (min(shape) <= 0 or m % bm or n % n_align or k % bk
            or (not group and k > 512) or (block and k % 512)):
        raise PolyUnsupported(f"incompatible FP8 shape {shape} for {tile} and scaling {scaled}")
