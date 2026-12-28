"""Importer type formatting and layout contracts."""

import pytest
import torch

from aic.core.codegen.layout import canonical_strides
from aic.core.dtypes import bfloat16, float32, int32
from aic.importer.common import ImporterEmitter, UnsupportedOp, memref_type, tensor_type


def test_importer_types():
    assert tensor_type(()) == f"tensor<{float32}>"
    assert tensor_type((2, 3), torch.bfloat16) == f"tensor<2x3x{bfloat16}>"
    assert memref_type((2, 3), torch.int32) == f"memref<2x3x{int32}>"
    assert memref_type((2, 3), torch.bfloat16, (8, 1)) == (
        f"memref<2x3x{bfloat16}, strided<[8, 1]>>"
    )
    emitter = ImporterEmitter()
    value = emitter.empty([2, 3], torch.bfloat16)
    assert emitter.dtype_of(value) == torch.bfloat16


@pytest.mark.parametrize("build", [tensor_type, memref_type])
def test_unsupported_dtype(build):
    with pytest.raises(UnsupportedOp):
        build((2, 3), torch.complex64)


def test_singleton_stride_policy():
    assert canonical_strides((2, 1, 3), (3, 99, 1)) is None
    assert canonical_strides((2, 1, 3), (8, 99, 1)) == [8, 3, 1]
    assert memref_type((7, 1), torch.int32, (1, 8)) == f"memref<7x1x{int32}, strided<[1, 8]>>"
