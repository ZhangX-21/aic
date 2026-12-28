"""CUDA tensor map parameter layout for TF32 GEMM."""

from dataclasses import dataclass

from ...common.ptx import tensor_map_param


@dataclass(frozen=True)
class TensorMaps:
    """TMA descriptors for A, B, C and the half-width B tile in the final wave."""

    m: int
    n: int
    k: int
    b_columns: int
    parts: int = 1
    paired: bool = False
    block_m: int = 128

    def patch(self, ptx, name, nargs):
        return tensor_map_param(ptx, nargs, 4 * 128, name=name)
