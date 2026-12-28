"""CUDA execution geometry for independent blocks and clusters."""

from dataclasses import dataclass

from aic.core.dtypes import float32
from aic.core.errors import PolyUnsupported
from aic.sched.matmul import Layout, MatmulGeometry
from aic.sched.nvgpu.common.tiling import CudaTiling, MmaConfig


@dataclass(frozen=True)
class CudaGeometry(MatmulGeometry):
    tiling: CudaTiling
    mma: MmaConfig | None = None

    @property
    def cluster_counts(self):
        """Logical cluster tiles along M and N. Never infer axis mapping from physical XYZ."""
        tile = self.tiling.cluster_tile
        return self.tile_counts(tile) if tile is not None else None

    @property
    def grid(self):
        """Default direct launch for independent CTAs. Other backends choose their own grid."""
        if self.distribution.persistent or self.tiling.cluster_shape != (1, 1, 1) or self.tiling.cluster_tile is not None:
            raise PolyUnsupported("the backend must choose a clustered or persistent launch grid")
        rows, cols = self.block_counts
        return cols, rows, self.distribution.split_k

    def require_dense_f32(self):
        """Capabilities shared by the current SIMT and mma.sync emitters."""
        p = self.problem
        if any(t != float32 for t in (p.dtype_a, p.dtype_b, p.dtype_acc, p.dtype_out)):
            raise PolyUnsupported("this matmul emitter requires FP32 buffers and accumulators")
        if any(order is not Layout.ROW_MAJOR for order in (self.layout.a, self.layout.b, self.layout.c)):
            raise PolyUnsupported("this matmul emitter requires row-major buffers")
        if self.tiling.cluster_shape != (1, 1, 1) or self.tiling.cluster_tile is not None:
            raise PolyUnsupported("this matmul emitter requires independent blocks")
        if self.tiling.warpgroup is not None or self.distribution.persistent:
            raise PolyUnsupported("this matmul emitter does not implement warpgroup or persistent scheduling")
