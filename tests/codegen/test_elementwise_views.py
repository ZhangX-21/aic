"""Vector legality for the shared Poly pointwise path."""

import pytest

from aic.core.codegen.nvgpu.generic.broadcast import vector_width
from aic.core.dtypes import bfloat16, float16, float32
from aic.problems.elementwise import ElementwiseProblem
from aic.core.linalg import Array, Operand
from aic.sched.nvgpu.common.elementwise import elementwise_schedule


@pytest.mark.parametrize("offset,width", [(0, 8), (4, 4), (2, 2), (1, 1)])
def test_slice_alignment(monkeypatch, offset, width):
    monkeypatch.setenv("AIC_VEC", "1")
    view = Array("x", [7, 32], dtype=bfloat16, strides=[40, 1])
    operand = Operand(view, dims=[0, 1], off=[0, offset])
    assert vector_width([operand], 1, 16) == width
    view.strides = [40, 2]
    assert vector_width([operand], 1, 16) == 1


def test_transposed_tiles():
    problem = ElementwiseProblem(
        (1024, 256), (0, 1), (bfloat16, bfloat16), bfloat16, transposed_input=True
    )
    assert elementwise_schedule(problem, (32, 8), 1).tiles == (4, 64, 1)
    assert elementwise_schedule(problem, (16, 8), 1).tiles == (16, 8, 1)


@pytest.mark.parametrize("dtype", [float16, float32])
def test_transposed_tiles_keep_default_for_other_types(dtype):
    problem = ElementwiseProblem((1024, 256), (0, 1), (dtype, dtype), dtype, transposed_input=True)
    assert elementwise_schedule(problem, (32, 8), 1).tiles == (32, 8, 1)
