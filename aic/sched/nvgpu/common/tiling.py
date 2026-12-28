"""CUDA matmul geometry. Each backend defines how its execution groups cooperate."""

from dataclasses import dataclass, replace

from aic.core.errors import PolyUnsupported
from aic.sched.matmul import MatmulTiling


def _check_shape(name, shape, rank):
    if not isinstance(shape, (tuple, list)) or len(shape) != rank or any(type(n) is not int or n <= 0 for n in shape):
        raise PolyUnsupported(f"{name} requires {rank} positive dimensions")
    return tuple(shape)


@dataclass(frozen=True)
class CudaTiling(MatmulTiling):
    """cluster_shape counts physical CTAs in XYZ. cluster_tile covers logical MNK."""

    cluster_shape: tuple[int, int, int] = (1, 1, 1)
    cluster_tile: tuple[int, int, int] | None = None
    warpgroup: tuple[int, int] | None = None
    warp: tuple[int, int] | None = None
    thread: tuple[int, int] | None = None
    k_slices: int = 1  # Independent partitions of BK within the CTA.

    def __post_init__(self):
        super().__post_init__()
        if type(self.k_slices) is not int or self.k_slices < 1 or self.block[2] % self.k_slices:
            raise PolyUnsupported("CTA K slices must divide BK")
        object.__setattr__(self, "cluster_shape", _check_shape("cluster_shape", self.cluster_shape, 3))
        for name in ("cluster_tile", "warpgroup", "warp", "thread"):
            tile = getattr(self, name)
            if tile is not None:
                object.__setattr__(self, name, _check_shape(name, tile, 3 if name == "cluster_tile" else 2))

    def resolve_cluster(self, axes):
        """Map physical CTA counts to logical M/N/K for a regular cluster.

        axes gives the XYZ index for each compute dimension. None leaves that
        dimension unchanged. Irregular mappings can supply cluster_tile directly.
        """
        if self.cluster_tile is not None or self.cluster_shape == (1, 1, 1) or axes is None:
            return self
        used = [axis for axis in axes if axis is not None]
        if len(axes) != 3 or len(set(used)) != len(used) or any(axis not in (0, 1, 2) for axis in used):
            raise PolyUnsupported("invalid cluster axis mapping")
        tile = tuple(size if axis is None else size * self.cluster_shape[axis]
                     for size, axis in zip(self.block, axes))
        return replace(self, cluster_tile=tile)


@dataclass(frozen=True)
class MmaConfig:
    """Instruction MNK and number of CTAs participating in a single MMA."""

    shape: tuple[int, int, int]
    cta_group: int = 1

    def __post_init__(self):
        object.__setattr__(self, "shape", _check_shape("MMA shape", self.shape, 3))
        if type(self.cta_group) is not int or self.cta_group <= 0:
            raise PolyUnsupported("cta_group must be positive")
