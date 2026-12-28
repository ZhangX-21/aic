"""MXFP8 launch constraints and descriptor binding."""
import pytest
import torch

from aic.core.codegen.nvgpu.sm100.projection.lowering import lower_projection
from aic.problems.mlp.projection import GateUpProblem
from aic.module.mlp.projection import GateUp
from aic.core.errors import PolyUnsupported


@pytest.mark.parametrize("rows", range(1, 9))
@pytest.mark.parametrize("quant_in", [False, True])
def test_launch(rows, quant_in):
    plan = lower_projection(GateUpProblem(rows, quant_in))
    assert plan.schedule.grid == 150
    assert plan.shared["total"] <= 227 * 1024
    assert plan.schedule.stages == (3 if quant_in and rows >= 5 else 4)


@pytest.mark.parametrize("problem", [
    GateUpProblem(0, True), GateUpProblem(9, False), GateUpProblem(1, True, outputs=4096),
    GateUpProblem(8, False, features=3584), GateUpProblem(1, None),
])
def test_rejected_shape(problem):
    with pytest.raises(PolyUnsupported):
        lower_projection(problem)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0), reason="needs SM100")
def test_bindings():
    fp8 = torch.float8_e4m3fn
    weight = torch.zeros(7168, 4096, device="cuda", dtype=fp8)
    scales = torch.full((7168, 128), 127, device="cuda", dtype=torch.uint8)
    x = torch.ones(1, 4096, device="cuda", dtype=torch.bfloat16)
    gate = GateUp(1)
    assert torch.count_nonzero(gate(x, weight, scales)) == 0
    for bad in (x.float(), x.cpu(), torch._neg_view(x), torch.empty(4097, device="cuda", dtype=x.dtype)[1:].view_as(x)):
        with pytest.raises(ValueError):
            gate(bad, weight, scales)
    with pytest.raises(ValueError):
        gate(x, weight, scales, scales[:1])
    with pytest.raises(ValueError):
        gate(x, weight, scales[:, :64])
    with pytest.raises(ValueError):
        GateUp(1, quant_in=False)(x.to(fp8), weight, scales)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0), reason="needs SM100")
@pytest.mark.parametrize("rows", [1, 4, 5, 8])
def test_projection_rebind(rows):
    halops = pytest.importorskip("halops")
    generator = torch.Generator(device="cuda").manual_seed(rows)
    raw = GateUp(rows, quant_in=False)
    fused = GateUp(rows)
    for amplitude in (0., 0.25, 2.):
        x = (torch.randn(rows, 4096, device="cuda", generator=generator) * amplitude).bfloat16()
        w = torch.randn(7168, 4096, device="cuda", generator=generator).to(torch.float8_e4m3fn)
        sw = torch.randint(118, 128, (7168, 128), dtype=torch.uint8, device="cuda", generator=generator)
        q, sa = halops.group_wise_quant(x, mode="w8a8-mxfp8", use_swizzle=False)
        expected = torch.empty(rows, 7168, device="cuda", dtype=x.dtype)
        halops.low_latency_mma_gemm(q, w, sa, sw, expected, sm_count=-1)
        for actual in (raw(q, w, sw, sa), fused(x, w, sw)):
            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
