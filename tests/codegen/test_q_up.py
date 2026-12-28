"""Static Q Up constraints and standalone input checks."""

import pytest
import torch

from aic.core.codegen.nvgpu.sm100.projection.lowering import lower_projection
from aic.problems.hca.projection import QUpProblem
from aic.module.hca.projection import QUp
from aic.core.errors import PolyUnsupported


@pytest.mark.parametrize("rows", range(1, 9))
def test_query_geometry(rows):
    plan = lower_projection(QUpProblem(rows))
    assert plan.schedule.split_k == 4
    assert plan.schedule.tile_rows == 32
    assert plan.shared["total"] <= 227 * 1024


@pytest.mark.parametrize("problem", [
    QUpProblem(0), QUpProblem(9), QUpProblem(True), QUpProblem(1, True),
    QUpProblem(1, features=2048), QUpProblem(1, outputs=4096),
])
def test_query_bounds(problem):
    with pytest.raises(PolyUnsupported):
        lower_projection(problem)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0), reason="SM100")
def test_query_buffers():
    op = QUp(1)
    fp8 = torch.float8_e4m3fn
    weight = torch.zeros(8192, 1024, device="cuda", dtype=fp8)
    sw = torch.full((8192, 32), 127, device="cuda", dtype=torch.uint8)
    q = torch.ones(1, 1024, device="cuda").to(fp8)
    sf = sw[:1].clone()
    assert not op(q, weight, sw, sf).count_nonzero()
    ones = torch.ones_like(weight, dtype=torch.float32).to(fp8)
    assert torch.all(op(q, ones, sw, sf) == 1024)
    assert not op(q, weight, sw, sf).count_nonzero()
    offset = torch.empty(33, device="cuda", dtype=torch.uint8)[1:].view(1, 32)
    for invalid in (None, sf.float(), sf[:, :-1], offset):
        with pytest.raises(ValueError):
            op(q, weight, sw, invalid)
    with pytest.raises(ValueError):
        op(q.view(2, 512), weight, sw, sf)
