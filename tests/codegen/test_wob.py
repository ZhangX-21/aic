"""SM100 HCA gate and WoB constraints."""

import pytest
import torch

from aic.core.codegen.nvgpu.sm100.projection.lowering import lower_projection
from aic.problems.hca.projection import GateProblem, WoBProblem
from aic.module.hca.projection import WoB
from aic.core.errors import PolyUnsupported


@pytest.mark.parametrize("spec", [GateProblem, WoBProblem])
@pytest.mark.parametrize("rows", range(1, 9))
def test_projection(spec, rows):
    plan = lower_projection(spec(rows))
    assert plan.schedule.split_k == 4
    assert plan.shared["total"] <= 227 * 1024


@pytest.mark.parametrize("spec", [GateProblem, WoBProblem])
def test_bounds(spec):
    for problem in (spec(0), spec(9), spec(True), spec(1, outputs=512),
                    spec(1, features=512), spec(1, not spec.quant_in)):
        with pytest.raises(PolyUnsupported):
            lower_projection(problem)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0), reason="SM100")
def test_gate_binding():
    op = WoB(1)
    x = torch.ones(1, 2048, device="cuda", dtype=torch.bfloat16)
    weight = torch.ones(4096, 2048, device="cuda").to(torch.float8_e4m3fn)
    scales = torch.full((4096, 64), 127, device="cuda", dtype=torch.uint8)
    offset = torch.empty(2049, device="cuda", dtype=x.dtype)[1:].view_as(x)
    for invalid in (None, x.float(), x[:, :-1], offset, x._neg_view()):
        with pytest.raises(ValueError):
            op(x, weight, scales, gate=invalid)
    for factor in (0.5, 0.0, 1.0):
        assert torch.all(op(x, weight, scales, gate=torch.full_like(x, factor)) == 2048 * factor)
