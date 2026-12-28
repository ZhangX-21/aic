import pytest

from aic.problems.hca.woa import WoAProblem
from aic.core.codegen.nvgpu.sm100.hca.woa_lowering import lower_woa, ring_layout


def test_woa():
    p = WoAProblem(2, 1024, 4096, 6)
    plan = lower_woa(p, 4, 2, 2)
    assert (plan.blocks, plan.threads, plan.columns) == (16, 128, 64)
    assert plan.ring.shared == 8 * 19456 + 64 + 16 + 1024
    assert ring_layout(18432, 8, 4).slot == 18432 * 8 + 72
    for cfg in ((3, 2, 1), (4, 2, 4), (4, 4, 1), (4, 2, 1, 1)):
        with pytest.raises(ValueError):
            lower_woa(p, *cfg)


@pytest.mark.parametrize("tokens,stride", [(True, 4096), (0, 4096), (17, 4160), (6, 4112)])
def test_woa_bounds(tokens, stride):
    with pytest.raises(ValueError):
        lower_woa(WoAProblem(2, 1024, 4096, tokens, stride), 4, 2, 2)


def test_woa_inputs():
    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("SM100")
    from aic.module.hca.woa import WoA

    op = WoA(1)
    fp8 = torch.float8_e4m3fn
    act = torch.ones(2, 1, 4096, device="cuda").to(fp8)
    weight = torch.zeros(2, 1024, 4096, device="cuda", dtype=fp8)
    asf = torch.full((128, 128), 127, device="cuda", dtype=torch.uint8)
    wsf = asf.repeat(16, 1).view(2, 1024, 128)
    inputs = [act, asf, weight, wsf]
    for i, tensor in enumerate(inputs):
        offset = tensor.new_empty(tensor.numel() + 1)[1:].view_as(tensor)
        for bad in (offset, tensor[:0], tensor.float()):
            with pytest.raises(ValueError):
                op(*inputs[:i], bad, *inputs[i+1:])
    with torch.cuda.stream(torch.cuda.Stream()), pytest.raises(ValueError):
        op(*inputs)
    with pytest.raises(ValueError):
        op(act.new_empty(2, 1, 4160)[:, :, :4096], asf, weight, wsf)
    assert not op(*inputs).count_nonzero()
    ones = torch.ones_like(weight, dtype=torch.float32).to(fp8)
    assert torch.all(op(act, asf, ones, wsf) == 4096)
    assert not op(*inputs).count_nonzero()


def test_postmix_projection():
    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("SM100")
    from aic.module.hca.woa import WoA

    op = WoA(6)
    groups = torch.arange(1, 9, device="cuda").view(8, 1, 1).expand(8, 6, 4096)
    groups = groups.contiguous().to(torch.float8_e4m3fn)
    scales = torch.full((128, 128), 127, device="cuda", dtype=torch.uint8)
    weights = torch.ones(2048, 4096, device="cuda").to(groups.dtype)
    weight_scales = scales.repeat(16, 1)
    inputs = [groups, scales, weights, weight_scales]
    for i, tensor in enumerate(inputs):
        offset = tensor.new_empty(tensor.numel() + 1)[1:].view_as(tensor)
        for bad in (offset, tensor[:1], tensor.float(), tensor.transpose(0, 1)):
            with pytest.raises(ValueError):
                op.project_postmix(*inputs[:i], bad, *inputs[i + 1:])
    out = op.project_postmix(*inputs)
    assert torch.all(out[:, :1024] == 4096)
    assert torch.all(out[:, 1024:] == 8192)


def test_woa_gate_stream_and_recovery():
    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("SM100")
    from aic.module.hca.woa import WoAGate

    op = WoAGate(1)

    def zeros(*shape):
        return torch.zeros(shape, device="cuda", dtype=torch.float8_e4m3fn)

    def scales(*shape):
        return torch.full(shape, 127, device="cuda", dtype=torch.uint8)

    args = [zeros(8, 1, 4096), scales(128, 128), zeros(1, 1024), scales(1, 32),
            zeros(2048, 4096), scales(2048, 128), zeros(2048, 1024), scales(2048, 32),
            zeros(4096, 2048), scales(4096, 64)]
    with torch.cuda.stream(op.side), pytest.raises(ValueError, match="stream"):
        op(*args)
    with pytest.raises(ValueError):
        op(args[0][:2], *args[1:])
    with pytest.raises(ValueError):
        op(*args[:3], args[3].float(), *args[4:])
    assert not op(*args).count_nonzero()


@pytest.mark.parametrize("regions", [False, True])
@pytest.mark.parametrize("tokens,stride", [(1, 4096), (6, 4160), (16, 4096)])
def test_woa_graph(tokens, stride, regions):
    from mlir import ir
    from aic.core.dialects.compute import register_dialect
    from aic.targets.nvgpu.common.woa import match_woa
    from aic.importer.hca.woa import import_woa
    from aic.core.errors import PolyUnsupported

    p = WoAProblem(2, 1024, 4096, tokens, stride)
    source = import_woa(p, regions=regions)
    assert match_woa(source, regions=regions) == p
    with pytest.raises(PolyUnsupported):
        match_woa(source, regions=not regions)
    store, = [line for line in source.splitlines() if "materialize_in_destination" in line]
    extra = store.split(" in restrict")[0].split()[-1]
    consumer = f"    %unused = arith.addf {extra}, {extra} : tensor<{tokens}x2048xbf16>"
    for bad in (source.replace(store, ""), source.replace(store, consumer + "\n" + store),
                source.replace("arith.constant 32 : index", "arith.constant 16 : index", 1),
                source.replace("arith.subf", "arith.addf", 1),
                source.replace("math.exp2", "math.exp", 1),
                source.replace("arith.mulf", "arith.addf", 1)):
        assert bad != source
        with ir.Context() as ctx:
            if regions:
                register_dialect(ctx)
            ir.Module.parse(bad)
        with pytest.raises(PolyUnsupported):
            match_woa(bad, regions=regions)


def test_woa_slot_and_prefetch_bounds():
    from aic.sched.nvgpu.sm100.hca.woa import woa_schedule

    p = WoAProblem(2, 1024, 4096, 6)
    plan = lower_woa(p, *woa_schedule(p))
    slot = plan.slot
    assert (slot.weight, slot.activation, slot.weight_scale, slot.activation_scale) == (0, 16384, 18432, 18944)
    assert slot.size == plan.ring.slot_bytes == slot.activation_scale + 512
    for depth in (0, 33, True):
        with pytest.raises(ValueError):
            lower_woa(p, 4, 2, 2, prefetch=depth)


@pytest.mark.parametrize("regions", [False, True])
@pytest.mark.parametrize("tokens,stride", [(16, 4096), (17, 4096), (16, 4112), (64, 4160)])
def test_woa_semantic_and_kernel_domains(tokens, stride, regions, monkeypatch):
    from aic.targets.nvgpu.sm100.hca.woa_binding import bind_woa
    from aic.targets.nvgpu.common.woa import match_woa
    from aic.importer.hca.woa import import_woa
    from aic.module.hca.woa import WoA
    from aic.sched.nvgpu.sm100.hca.woa import woa_schedule

    monkeypatch.setenv("AIC_COMPUTE_REGIONS", str(int(regions)))
    p = WoAProblem(2, 1024, 4096, tokens, stride)
    source = import_woa(p, regions=regions)
    assert match_woa(source, regions=regions) == p
    if (tokens, stride) == (16, 4096):
        assert lower_woa(p, *woa_schedule(p)).problem == p
        return
    with pytest.raises(ValueError, match="geometry"):
        woa_schedule(p)
    with pytest.raises(ValueError, match="geometry"):
        bind_woa(source=source, regions=regions)
    with pytest.raises(ValueError, match="geometry"):
        WoA(tokens, stride)


@pytest.mark.parametrize("regions", [False, True])
@pytest.mark.parametrize("groups,n,k", [(1, 1024, 4096), (2, 64, 4096), (2, 1024, 512)])
def test_woa_target_shape_is_checked_by_schedule(groups, n, k, regions):
    from aic.targets.nvgpu.common.woa import match_woa
    from aic.importer.hca.woa import import_woa
    from aic.sched.nvgpu.sm100.hca.woa import woa_schedule

    p = WoAProblem(groups, n, k, 6)
    assert match_woa(import_woa(p, regions=regions), regions=regions) == p
    with pytest.raises(ValueError, match="geometry"):
        woa_schedule(p)


@pytest.mark.parametrize("problem", [
    WoAProblem(2, 1024, 4096, 65),
    WoAProblem(2, 63, 4096, 6),
    WoAProblem(2, 1024, 96, 6),
    WoAProblem(2, 1024, 4096, 6, 4095),
    WoAProblem(0, 1024, 4096, 6),
])
def test_woa_import_requires_addressable_scales_and_rows(problem):
    from aic.importer.hca.woa import import_woa

    with pytest.raises(ValueError, match="scale layout"):
        import_woa(problem, regions=False)


@pytest.mark.parametrize("capacity", [0, -1, True, 1.5, None])
def test_woa_weight_capacity(capacity):
    from aic.module.hca.woa import WoA

    with pytest.raises(ValueError, match="weight map capacity"):
        WoA(6, weight_capacity=capacity)


def test_hca_weight_maps_across_capture():
    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("SM100")
    from aic.module.hca.hca_tail import HcaOutput

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        op = HcaOutput(6, weight_capacity=37).woa
        weights = [torch.full((2048, 4096), i % 4, device="cuda").to(torch.float8_e4m3fn)
                   for i in range(38)]
        groups = torch.ones(8, 6, 4096, device="cuda").to(weights[0].dtype)
        scales = torch.full((128, 128), 127, device="cuda", dtype=torch.uint8)
        weight_scales = scales.repeat(16, 1)

        def evaluate():
            return [op.project_postmix(groups, scales, w, weight_scales) for w in weights[:-1]]

        expected = evaluate()
        assert len(op.maps) == 37
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = evaluate()
            with pytest.raises(RuntimeError, match="warm up WoA"):
                op._weight_map(weights[-1])
        graph.replay()
        assert all(torch.equal(x, y) for x, y in zip(expected, captured, strict=True))
        op._weight_map(weights[-1])
        assert list(op.maps) == [weights[-1].data_ptr()]
