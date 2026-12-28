"""The SiTU branches share the gate read, while the up slice has a different offset."""

from aic.core.codegen.nvgpu.generic.broadcast import vector_width
from aic.core.dtypes import bfloat16
from aic.fusion.generic import _merge_duplicate_operands
from aic.core.linalg import Array, Operand, Stmt


def test_situ_slice_identity(monkeypatch):
    monkeypatch.setenv("AIC_VEC", "1")
    x = Array("gate_up", [7, 7168], dtype=bfloat16)
    gate = Operand(x, dims=[0, 1])
    repeated_gate = Operand(x, dims=[0, 1], off=[0, 0])
    up = Operand(x, dims=[0, 1], off=[0, 3584])
    statement = Stmt(
        name="gate_reads",
        ndim=2,
        bounds=[7, 3584],
        iters=["parallel", "parallel"],
        ins=[gate, repeated_gate, up],
        out=Operand(Array("out", [7, 3584], dtype=bfloat16), dims=[0, 1]),
        out_read=False,
        body=[],
        yield_name="second",
        in_args=["first", "second", "up"],
        out_arg="out",
    )
    _merge_duplicate_operands(statement)
    assert statement.ins == [gate, up]
    assert statement.in_args == ["first", "up"]
    assert statement.yield_name == "first"
    assert vector_width(statement.ins, 1, 3584) == 8
    up.off[1] -= 1
    assert vector_width(statement.ins, 1, 3584) == 1
