"""C128 plan geometry, binding and write-only launches."""

import pytest
import torch

from aic.problems.hca.c128 import C128Problem
from aic.module.hca.c128 import C128
from aic.core.codegen.nvgpu.sm100.hca.input_lowering import C128Plan, lower_c128


def test_geometry():
    for writes in (0, 1, 4, 5, 8, 9):
        assert lower_c128(C128Problem(3, writes)) == C128Plan(48, 512, writes, 256)
    assert lower_c128(C128Problem(0, 0)).compress_grid == 0


@pytest.mark.parametrize("args", [(-1, 1), (2, -1), (True, 1), (0, 65536), (3.0, 2)])
def test_reject(args):
    with pytest.raises(ValueError):
        lower_c128(C128Problem(*args))


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0), reason="SM100")
def test_binding():
    op = C128()
    state = torch.zeros(1, 128, 1024, device="cuda")
    x = torch.randn(2, 1024, device="cuda")
    ape = torch.zeros(128, 512, device="cuda")
    pc = torch.zeros(1, 16, device="cuda", dtype=torch.uint8)
    pw = torch.tensor([[1, 127]], device="cuda", dtype=torch.int32).view(torch.uint8)
    for invalid in (x.half(), x._neg_view(), x[:, :-1], state[0, :2]):
        with pytest.raises(ValueError):
            op(state, invalid, ape, pc, pw)
    with pytest.raises(ValueError):
        op(state, x, ape, pc, pw, x[:1, :512])
    assert op(state, x, ape, pc[:0], pw).shape == (0, 512)
    assert torch.equal(state[0, 127], x[1])
    assert op.build(0, 1) is op.build(0, 1)
    assert op.build(0, 0) == (None, None)
    pc.view(torch.int32)[0, 1] = 128 << 16
    out = op(state, x, ape, pc, pw[:0])
    assert torch.isfinite(out).all()
