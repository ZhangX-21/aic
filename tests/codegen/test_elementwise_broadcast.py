"""Vector legality for the shared Poly pointwise path."""

from aic.core.codegen.nvgpu.generic.broadcast import vector_width
from aic.core.dtypes import bfloat16, float32
from aic.core.linalg import Array, Operand


def test_broadcast_axis(monkeypatch):
    monkeypatch.setenv("AIC_VEC", "1")
    value = Operand(Array("x", [7, 32], dtype=bfloat16), dims=[0, 1])
    weight = Operand(Array("w", [32], dtype=float32, align=4), dims=[1])
    assert vector_width([value, weight], 1, 32) == 1
    shared = Operand(Array("s", [7], dtype=float32, align=4), dims=[0])
    assert vector_width([value, shared], 1, 32) == 8
    monkeypatch.setenv("AIC_VEC", "0")
    assert vector_width([value, shared], 1, 32) == 1
