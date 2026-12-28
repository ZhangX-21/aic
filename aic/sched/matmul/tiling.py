"""Block geometry shared by target-specific tilings."""

from dataclasses import dataclass

from aic.core.errors import PolyUnsupported


@dataclass(frozen=True)
class MatmulTiling:
    block: tuple[int, int, int]

    def __post_init__(self):
        if not isinstance(self.block, (tuple, list)) or len(self.block) != 3 or any(
                type(dim) is not int or dim <= 0 for dim in self.block):
            raise PolyUnsupported("matmul requires three positive block dimensions")
        object.__setattr__(self, "block", tuple(self.block))

    def partitions(self, tile):
        """Number of subtiles along M and N for a uniform block partition."""
        bm, bn, _ = self.block
        if len(tile) != 2 or min(tile) <= 0 or bm % tile[0] or bn % tile[1]:
            raise PolyUnsupported("matmul subtile must evenly divide its block")
        return bm // tile[0], bn // tile[1]
