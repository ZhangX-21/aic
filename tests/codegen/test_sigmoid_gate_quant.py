import pytest

from aic.problems.mla.sigmoid_gate_quant import GateQuantProblem
from aic.core.codegen.nvgpu.sm100.mla.decode_lowering import lower_sigmoid_gate_quant


@pytest.mark.parametrize("threads", [32, 64, 128, 256])
def test_geometry(threads):
    p = GateQuantProblem(3, 4096, 4160, 4112)
    plan = lower_sigmoid_gate_quant(p, threads)
    assert plan.problem == p
    assert plan.grid == (3 * 512 // threads, 1, 1)
    assert plan.block == (threads, 1, 1)


@pytest.mark.parametrize("args", [
    (0, 4096, 4096, 4096), (9, 4096, 4096, 4096), (1, 2048, 4096, 4096),
    (1, 4096, 4088, 4096), (1, 4096, 4096, 4097), (1, 4096, 2**31, 4096),
])
def test_reject(args):
    with pytest.raises(ValueError):
        lower_sigmoid_gate_quant(GateQuantProblem(*args))


def test_incomplete_block():
    with pytest.raises(ValueError):
        lower_sigmoid_gate_quant(GateQuantProblem(1, 4096, 4096, 4096), 96)
