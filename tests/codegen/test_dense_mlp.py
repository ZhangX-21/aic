"""Exercise the opt-in FX entry with a local SGLang interface fixture."""

import sys
from types import SimpleNamespace as NS

import pytest
import torch

from aic.module.mlp import mlp
from aic.module.mlp.dense_mlp import DenseMLP, DenseMLPTP4
from torch.profiler import ProfilerActivity, profile
from aic.backend import _compile_partitions
from aic.importer.registry import module_bindings


def original(x, dep, module_id):
    return x + (0 if dep is None else dep) + module_id


class Activation:
    beta = 4.
    linear_beta = 25.


@pytest.fixture
def graph(monkeypatch):
    monkeypatch.setattr(torch.ops, "sglang", NS(module_mlp=NS(default=original)))
    monkeypatch.setattr(mlp, "_SINGLE_DEVICE", {})
    parallel = NS(tp_size=1, attn_dp_size=1)
    first = NS(bias=None, reduce_results=True, parallel_group="tp", plan=NS())
    last = NS(bias=None, reduce_results=True, parallel_group="tp", plan=NS())
    layer = NS(_dense_replicated=False, mlp=NS(act_fn=Activation(), gate_up_proj=first, down_proj=last))
    layers = {3: layer}
    mlp.set_mlp_module_resolver(layers.get)
    for path, interface in {
        "runtime_context": NS(get_parallel=lambda: parallel),
        "layers.activation": NS(SituAndMul=Activation),
        "layers.moe.utils": NS(should_skip_mlp_all_reduce=lambda: False),
        "layers.quantization.ernie55_low_latency_gemm": NS(Ernie5_5LowLatencyGemm=NS(PLAN_ATTR="plan")),
        "layers.dp_attention": NS(is_enable_moe_cp_allgather=lambda: False),
    }.items():
        monkeypatch.setitem(sys.modules, "sglang.srt." + path, interface)
    fx = torch.fx.Graph()
    fx.output(fx.call_function(original, (fx.placeholder("x"), fx.placeholder("dep"), 3)))
    gm = torch.fx.GraphModule({}, fx)
    monkeypatch.setenv("AIC_MLP_MODULE", "0")
    assert not module_bindings(gm)
    monkeypatch.setenv("AIC_MLP_MODULE", "1")
    gm = _compile_partitions(gm)
    assert any(node.target is mlp.decode_mlp for node in gm.graph.nodes)
    try:
        yield gm, layer.mlp, parallel, layers
    finally:
        mlp.set_mlp_module_resolver(None)


def test_fallback(graph):
    gm, _, parallel, _ = graph
    for parallel.tp_size in (1, 4):
        assert gm(torch.tensor(1), 2) == 6


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0), reason="needs SM100")
def test_single_device(graph):
    gm, model, parallel, layers = graph
    x = torch.ones(4, 4096, dtype=torch.bfloat16, device="cuda")
    for proj, n, k in ((model.gate_up_proj, 7168, 4096), (model.down_proj, 4096, 3584)):
        proj.plan.weight = torch.zeros(n, k, device="cuda", dtype=torch.float8_e4m3fn)
        proj.plan.sfb = torch.full((n, k // 32), 127, device="cuda", dtype=torch.uint8)
    assert not gm(x, 2).any()
    assert len(mlp._SINGLE_DEVICE) == 1
    def broken_lookup(module_id):
        raise RuntimeError("lookup failed")

    layer = layers.pop(3)
    with profile(activities=[ProfilerActivity.CUDA]) as fallback:
        for lookup in (layers.get, layers.__getitem__, broken_lookup, None):
            mlp.set_mlp_module_resolver(lookup)
            assert torch.equal(gm(x, 2), original(x, 2, 3))
            assert torch.equal(mlp.aic_module_mlp(x, 2, 3), original(x, 2, 3))
        torch.cuda.synchronize()
    native = ["gate_up_mxfp8", "situ_mxfp8", "down_mxfp8"]
    assert not any(event.key in native for event in fallback.events())

    # Restore the same ID with new weights and reuse the warmed geometry.
    layers[3] = layer
    mlp.set_mlp_module_resolver(layers.get)
    for projection in (model.gate_up_proj, model.down_proj):
        projection.plan = NS(weight=torch.ones_like(projection.plan.weight, dtype=torch.bfloat16).to(torch.float8_e4m3fn),
                             sfb=torch.full_like(projection.plan.sfb, 120))
    with profile(activities=[ProfilerActivity.CUDA]) as restored:
        rebound = gm(x, 2)
        torch.cuda.synchronize()
    kernels = [event.key for event in restored.events() if event.device_type == torch.autograd.DeviceType.CUDA]
    assert kernels == native
    assert rebound.all()
    assert torch.equal(mlp.aic_module_mlp(x, 2, 3), rebound)
    for bad in (x[:0], x.repeat(3, 1), x.float(), torch._neg_view(x), x[:, :-1]):
        assert torch.equal(gm(bad, 2), original(bad, 2, 3))
    for target, field, value in (
        (parallel, "tp_size", 4), (parallel, "attn_dp_size", 2), (model.act_fn, "beta", 5.),
        (model.gate_up_proj, "bias", x), (model.down_proj, "bias", x),
        (model, "act_fn", NS(beta=4., linear_beta=25.)), (model.down_proj.plan, "sfb", None),
    ):
        saved = getattr(target, field)
        setattr(target, field, value)
        assert torch.equal(gm(x, 2), original(x, 2, 3))
        setattr(target, field, saved)
    assert gm(x, 2).all()
    with pytest.raises(ValueError):
        DenseMLP(1)(x, None, None, None, None)


def test_tp4_requires_workspace():
    with pytest.raises(ValueError, match="DownWorkspace"):
        DenseMLPTP4(1, None)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0), reason="needs SM100")
def test_tp4_preflight(graph, monkeypatch):
    from aic.module.mlp.projection import DownWorkspace

    gm, model, parallel, layers = graph
    parallel.tp_size = 4
    x = torch.ones(4, 4096, dtype=torch.bfloat16, device="cuda")
    for proj, n, k in ((model.gate_up_proj, 7168, 4096), (model.down_proj, 4096, 3584)):
        proj.plan.weight = torch.zeros(n, k, device="cuda", dtype=torch.float8_e4m3fn)
        proj.plan.sfb = torch.full((n, k // 32), 127, device="cuda", dtype=torch.uint8)
    ws = object.__new__(DownWorkspace)
    ws.stream = torch.cuda.current_stream()
    ws.reserved = []
    op = object.__new__(DenseMLPTP4)
    op.down = NS(rows=4, device=x.device, workspace=ws)
    op.activation = NS(plan=NS(problem=NS(fast_activation=True)))
    calls = []

    def run(self, *args):
        calls.append(args)
        return args[0]

    monkeypatch.setattr(DenseMLPTP4, "__call__", run)
    monkeypatch.setattr(mlp, "_tp4_resolver", None)
    assert torch.equal(gm(x, None), original(x, None, 3))
    mlp.set_mlp_tp4_resolver(lambda layer, rows: op if layer is layers[3] and rows == 4 else None)
    with torch.cuda.stream(torch.cuda.Stream()):
        assert torch.equal(gm(x, None), original(x, None, 3))
    ws.reserved = [(x.data_ptr(), x.data_ptr() + x.nbytes)]
    assert torch.equal(gm(x, None), original(x, None, 3))
    ws.reserved.clear()
    assert not calls
    op.activation.plan.problem.fast_activation = False
    assert torch.equal(gm(x, None), original(x, None, 3))
    op.activation.plan.problem.fast_activation = True
    dep = torch.tensor(2, device=x.device)
    assert torch.equal(gm(x, dep), original(x, dep, 3))
    assert not calls
    assert gm(x, None) is x and len(calls) == 1
    assert calls[0][1] is model.gate_up_proj.plan.weight
    assert not mlp._SINGLE_DEVICE

    def fail(self, *args):
        raise RuntimeError("launch failed")

    monkeypatch.setattr(DenseMLPTP4, "__call__", fail)
    with pytest.raises(RuntimeError, match="launch failed"):
        gm(x, None)


@pytest.mark.parametrize("stage", ["gate_up", "activation", "down", "capture"])
def test_single_decline_and_retry(graph, monkeypatch, stage):
    from aic.module.mlp import dense_mlp
    from aic.core.errors import PolyUnsupported

    gm, _, _, _ = graph
    x = torch.ones(1)
    calls = []
    monkeypatch.setattr(DenseMLP, "supports", staticmethod(lambda *args: True))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: stage == "capture")
    monkeypatch.setattr(torch.ops.sglang.module_mlp, "default", lambda *a: calls.append("original") or original(*a))

    def prepare(name):
        if name == stage:
            raise PolyUnsupported(name)

        def launch(*args):
            calls.append(name)
            if stage == "error":
                raise PolyUnsupported("execution")
            return (x, x) if name == "activation" else x

        return launch

    monkeypatch.setattr(dense_mlp, "GateUp", lambda rows: prepare("gate_up"))
    monkeypatch.setattr(dense_mlp, "SituQuant", lambda rows, *, fast_activation: prepare("activation"))
    monkeypatch.setattr(dense_mlp, "Down", lambda rows: prepare("down"))
    assert gm(x, None) == 4
    assert calls == ["original"] and not mlp._SINGLE_DEVICE
    calls.clear()
    stage = None
    assert gm(x, None) is x
    assert calls == ["gate_up", "activation", "down"]
    calls.clear()
    stage = "error"
    with pytest.raises(PolyUnsupported, match="execution"):
        gm(x, None)
    assert calls == ["gate_up"]
