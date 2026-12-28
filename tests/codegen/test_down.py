"""Down projection geometry, binding guards and output bits."""

import pytest
import torch

from aic.core.codegen.nvgpu.sm100.projection.lowering import lower_projection
from aic.problems.mlp.projection import DownProblem
from aic.module.mlp.projection import Down
from aic.core.errors import PolyUnsupported


@pytest.mark.parametrize("rows", range(1, 9))
@pytest.mark.parametrize("quant_in", [False, True])
def test_down_geometry(rows, quant_in):
    plan = lower_projection(DownProblem(rows, quant_in))
    assert plan.schedule.grid * plan.schedule.tile_rows == 4096
    assert plan.schedule.split_k == 2
    assert plan.shared["total"] <= 227 * 1024


@pytest.mark.parametrize("problem", [
    DownProblem(0), DownProblem(9), DownProblem(True), DownProblem(1, None),
    DownProblem(2, features=4096), DownProblem(3, outputs=7168),
])
def test_invalid_shape(problem):
    with pytest.raises(PolyUnsupported):
        lower_projection(problem)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0), reason="needs SM100")
@pytest.mark.parametrize("rows", [1, 4, 7, 8])
def test_down_rebind(rows):
    halops = pytest.importorskip("halops")
    generator = torch.Generator(device="cuda").manual_seed(rows)
    raw = Down(rows)
    fused = Down(rows, quant_in=True)
    for amplitude in (0., 0.25, 2.):
        x = (torch.randn(rows, 3584, device="cuda", generator=generator) * amplitude).bfloat16()
        w = torch.randn(4096, 3584, device="cuda", generator=generator).to(torch.float8_e4m3fn)
        sw = torch.randint(118, 128, (4096, 112), dtype=torch.uint8, device="cuda", generator=generator)
        q, sa = halops.group_wise_quant(x, mode="w8a8-mxfp8", use_swizzle=False)
        expected = torch.empty(rows, 4096, device="cuda", dtype=x.dtype)
        halops.low_latency_mma_gemm(q, w, sa, sw, expected, sm_count=-1)
        for actual in (raw(q, w, sw, sa), fused(x, w, sw)):
            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    for invalid in (None, sa[:, :-1], sa.float(), torch.empty(sa.numel() + 1, device="cuda", dtype=sa.dtype)[1:].view_as(sa)):
        with pytest.raises(ValueError):
            raw(q, w, sw, invalid)
    with pytest.raises(ValueError):
        fused(torch._neg_view(x), w, sw)
