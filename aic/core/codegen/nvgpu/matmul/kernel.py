"""Generated CUDA products, auxiliary kernels and their launch bindings."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .common.padding import Padding
    from .tcgen05.tensor_map import TensorMaps


@dataclass(frozen=True)
class MatmulKernel:
    text: str
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    smem: int = 0
    scalars: tuple[int, ...] = ()
    split_k: int = 1
    tensor_maps: TensorMaps | None = None
    requires_initial_output: bool = False


@dataclass(frozen=True)
class MatmulProgram:
    product: MatmulKernel
    reduction: MatmulKernel | None = None
    workspace: tuple[int, ...] = ()
    padding: Padding | None = None
    name: str = "aic_mm"
    reduction_name: str = "aic_reduce_k"
    input_shapes: tuple[tuple[int, ...], ...] = ()

    # All stage records and shapes are immutable. Only emit_program records
    # their association, and dataclasses.replace drops this non-init field.
    _emission: tuple | None = field(default=None, init=False, repr=False, compare=False)

    def _binding_fields(self):
        return (self.product, self.reduction, self.workspace, self.padding,
                self.name, self.reduction_name, self.input_shapes)

    def __reduce__(self):
        # Serialized programs are data only. Loading one never grants permission
        # to bind a kernel assembled outside the compiler.
        return MatmulProgram, self._binding_fields()

    @property
    def extra_count(self):
        return len(self.input_shapes[2:])
