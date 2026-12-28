"""FX rewrites and partition binding must leave the caller's graph executable."""
from copy import deepcopy

import pytest
import torch

from aic import backend
from aic.importer import registry


class CountCalls(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return x + 1


def make_graph():
    root = torch.nn.Module()
    root.register_parameter("weight", torch.nn.Parameter(torch.tensor([2.0])))
    root.register_buffer("bias", torch.tensor([3.0]))
    root.aic_partition_add_tensor = CountCalls()  # exercise a collision with the partition prefix
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    w = graph.get_attr("weight")
    b = graph.get_attr("bias")
    add = graph.call_function(torch.ops.aten.add.Tensor, (x, w))
    call = graph.call_module("aic_partition_add_tensor", (add,))
    foreign = graph.call_function(torch.neg, (call,))
    mul = graph.call_function(torch.ops.aten.mul.Tensor, (foreign, b))
    graph.output((mul, x))
    for node in graph.nodes:
        node.meta["val"] = torch.ones(1)
    return torch.fx.GraphModule(root, graph)


def rewrite(gm):
    # A deliberately visible speculative rewrite. It cannot escape on decline.
    gm = torch.fx.GraphModule(gm, deepcopy(gm.graph))
    node = next(n for n in gm.graph.nodes if n.target is torch.neg)
    node.target = torch.abs
    node.meta["changed"] = True
    gm.recompile()
    return gm


@pytest.fixture
def original(monkeypatch):
    monkeypatch.setattr(backend, "_EAGER", False)
    monkeypatch.setattr(backend, "reinplace", rewrite)
    for key in ("AIC_DISABLE_PASSES", "AIC_EAGER_OPS", "AIC_COMPILE_OPS", "AIC_COMPILE_FROM"):
        monkeypatch.delenv(key, raising=False)
    gm = make_graph()
    code, nodes = gm.code, tuple(gm.graph.nodes)
    state = [(n.target, n.args, n.kwargs, tuple(n.users), dict(n.meta)) for n in nodes]
    weight, bias, counter = gm.weight, gm.bias, gm.aic_partition_add_tensor
    yield gm
    gm.graph.lint()
    assert gm.code == code and tuple(gm.graph.nodes) == nodes
    assert [(n.target, n.args, n.kwargs, tuple(n.users), n.meta) for n in nodes] == state
    assert gm.weight is weight and gm.bias is bias and gm.aic_partition_add_tensor is counter
    assert list(gm.children()) == [counter]


@pytest.mark.parametrize("mode", ["eager", "decline", "whole", "partial", "all_parts"])
def test_forward_selection(original, monkeypatch, mode):
    gm = original
    x = torch.tensor([4.0])
    attempts, launches = [], []
    monkeypatch.setattr(backend, "_EAGER", mode == "eager")

    def compile_graph(sub, args):
        targets = [n.target for n in sub.graph.nodes if n.op == "call_function"]
        if torch.abs in targets:
            assert sub is not gm and sub.weight is gm.weight and sub.bias is gm.bias
            assert sub.aic_partition_add_tensor is gm.aic_partition_add_tensor
            attempts.append("whole")
            return sub.forward if mode == "whole" else None
        target, = targets
        attempts.append(target)
        if mode == "decline" or (mode == "partial" and target is torch.ops.aten.mul.Tensor):
            return None

        def run(*inputs):
            launches.append(target)
            return [sub(*inputs)]
        return run

    monkeypatch.setattr(backend, "_compile", compile_graph)
    run = backend._fw_compiler(gm, [x])
    assert gm.aic_partition_add_tensor.calls == 0 and not launches
    if mode in ("eager", "decline"):
        assert run == gm.forward
    if mode == "eager":
        assert not attempts
    elif mode == "whole":
        assert attempts == ["whole"]
    else:
        assert attempts[0] == "whole"
        assert set(attempts[1:]) == {torch.ops.aten.add.Tensor, torch.ops.aten.mul.Tensor}
    if mode == "partial":
        assert any(n.target is torch.ops.aten.mul.Tensor for n in run.__self__.graph.nodes)
    gm.bias.fill_(5)
    out, alias = run(x)
    assert alias is x and out.item() == (35 if mode == "whole" else -35)
    assert gm.aic_partition_add_tensor.calls == 1
    expected = [torch.ops.aten.add.Tensor, torch.ops.aten.mul.Tensor]
    assert launches == {"partial": expected[:1], "all_parts": expected}.get(mode, [])


def test_no_replay_after_launch(original, monkeypatch):
    def compile_graph(gm, args):
        def run(x):
            gm.aic_partition_add_tensor(x)
            raise RuntimeError("after write")
        return run

    monkeypatch.setattr(backend, "_compile", compile_graph)
    run = backend._fw_compiler(original, [torch.ones(1)])
    with pytest.raises(RuntimeError, match="after write"):
        run(torch.ones(1))
    assert original.aic_partition_add_tensor.calls == 1


@pytest.mark.parametrize("disabled", [False, True])
def test_guarded_adapter_is_independent_of_declined_rewrite(monkeypatch, disabled):
    from types import SimpleNamespace

    from aic.module.mlp import mlp

    calls = []

    def business(x, dep, module_id):
        calls.append(module_id)
        return x + module_id

    monkeypatch.setattr(torch.ops, "sglang", SimpleNamespace(module_mlp=SimpleNamespace(default=business)))
    monkeypatch.setattr(mlp, "_resolve_layer", lambda _: None)
    monkeypatch.setenv("AIC_MLP_MODULE", "1")
    monkeypatch.setenv("AIC_DISABLE_PASSES", "mlp_module" if disabled else "")
    monkeypatch.setattr(backend, "reinplace", rewrite)
    monkeypatch.setattr(backend, "_EAGER", False)
    monkeypatch.setattr(backend, "_compile", lambda *_: None)
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    call = graph.call_function(business, (x, None, 7))
    graph.output((graph.call_function(torch.neg, (call,)),))
    gm = torch.fx.GraphModule({}, graph)
    arg = torch.ones(1)
    run = backend._fw_compiler(gm, [arg])
    assert (run == gm.forward) == disabled
    assert (mlp.decode_mlp in [n.target for n in run.__self__.graph.nodes]) == (not disabled)
    assert run(arg)[0].item() == -8 and calls == [7]
    assert call.target is business and call in gm.graph.nodes


@pytest.mark.parametrize("opaque", [False, True])
def test_partition_keeps_reads_on_each_side_of_write(monkeypatch, opaque):
    # The two reads share x, but neither depends on the copy_ return value.
    # A single FX partition would move the first read past the write.
    def write(dst, src):
        return dst.copy_(src)

    monkeypatch.setattr(backend, "_TARGET", "cpu")
    monkeypatch.setattr(backend, "_EAGER", False)
    graph = torch.fx.Graph()
    x, y, z = [graph.placeholder(name) for name in ("x", "y", "z")]
    before = graph.call_function(torch.ops.aten.add.Tensor, (x, y))
    target = write if opaque else torch.ops.aten.copy_.default
    graph.call_function(target, (x, z))
    after = graph.call_function(torch.ops.aten.mul.Tensor, (before, x))
    graph.output((after,))
    for node in graph.nodes:
        node.meta["val"] = torch.ones(4)
    gm = torch.fx.GraphModule({}, graph)
    args = [torch.full((4,), value) for value in (2., 3., 7.)]
    run = backend._fw_compiler(gm, args)
    calls = [n for n in run.__self__.graph.nodes if n.op.startswith("call_")]
    assert [n.op for n in calls] == ["call_module", "call_function", "call_module"]
    assert calls[1].target is target
    result, = run(*args)
    assert torch.equal(result, torch.full((4,), 35.))
    assert torch.equal(args[0], args[2])


def test_new_module_binds_once_without_graph_copy(monkeypatch):
    from types import SimpleNamespace

    events = []

    def business(x):
        events.append("original")
        return x + 1

    def guarded(x):
        events.append("guard")
        return business(x)

    monkeypatch.setattr(registry, "ATEN", registry.ATEN.copy())

    @registry.register("example.increment.default")
    def resolve(node):
        assert node is call
        events.append("bind")
        return guarded

    monkeypatch.setattr(backend, "_EAGER", False)
    monkeypatch.setattr(torch.ops, "example", SimpleNamespace(increment=SimpleNamespace(default=business)))
    graph = torch.fx.Graph()
    call = graph.call_function(business, (graph.placeholder("x"),))
    graph.output((call,))
    gm = torch.fx.GraphModule({}, graph)

    def decline(candidate, args):
        assert candidate is gm
        return None

    monkeypatch.setattr(backend, "_compile", decline)
    x = torch.tensor([4.])
    run = backend._fw_compiler(gm, [x])
    assert events == ["bind"]
    assert run(x)[0].item() == 5
    assert events == ["bind", "guard", "original"]
    assert call.target is business


@pytest.mark.parametrize("decline", [False, True])
def test_partition_extracted_once_with_ordered_outputs(monkeypatch, decline):
    from unittest.mock import Mock

    graph = torch.fx.Graph()
    x, y = graph.placeholder("x"), graph.placeholder("y")
    add = graph.call_function(torch.ops.aten.add.Tensor, (x, y))
    mul = graph.call_function(torch.ops.aten.mul.Tensor, (add, x))
    neg = graph.call_function(torch.neg, (mul,))
    graph.output((neg, add, mul))
    for node in graph.nodes:
        node.meta["val"] = torch.ones(2)
    gm = torch.fx.GraphModule({}, graph)
    extract = Mock(wraps=backend.fuse_as_graphmodule)
    monkeypatch.setattr(backend, "fuse_as_graphmodule", extract)
    monkeypatch.setattr(backend, "_EAGER", False)
    monkeypatch.setattr(backend, "_TARGET", "cpu")
    if decline:
        monkeypatch.setattr(backend, "_compile", lambda *_: None)
    args = (torch.tensor([2., 3.]), torch.tensor([4., 5.]))
    run = backend._fw_compiler(gm, args)
    assert extract.call_count == 1
    assert (run == gm.forward) == decline
    torch.testing.assert_close(run(*args), gm(*args))


@pytest.mark.parametrize("flag,op", [
    ("AIC_HCA_TAIL", "module_attention"),
    ("AIC_MLA_TAIL", "module_attention"),
    ("AIC_FUSE_MHC", "halops_fused_all_reduce_mhc"),
])
def test_backend_installs_registered_target(monkeypatch, flag, op):
    from types import SimpleNamespace

    def original(x):
        return x

    monkeypatch.setattr(torch.ops, "sglang", SimpleNamespace(**{op: SimpleNamespace(default=original)}))
    for key in ("AIC_HCA_TAIL", "AIC_MLA_TAIL", "AIC_FUSE_MHC", "AIC_DISABLE_PASSES"):
        monkeypatch.delenv(key, raising=False)
    graph = torch.fx.Graph()
    call = graph.call_function(original, (graph.placeholder("x"),))
    graph.output((call,))
    gm = torch.fx.GraphModule({}, graph)
    assert registry.module_bindings(gm) == {}
    monkeypatch.setenv(flag, "1")
    target = registry.module_bindings(gm)[call]
    assert call.target is original
    monkeypatch.setattr(backend, "_EAGER", False)
    monkeypatch.setattr(backend, "_compile", lambda *_: None)
    run = backend._fw_compiler(gm, [torch.ones(1)])
    assert [n.target for n in run.__self__.graph.nodes if n.op == "call_function"] == [target]
    assert call.target is original


def test_triton_reinplace_preserves_original_and_honors_disable(monkeypatch):
    import operator

    functional = torch.ops.higher_order.triton_kernel_wrapper_functional
    mutation = torch.ops.higher_order.triton_kernel_wrapper_mutation
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    buf = graph.call_function(torch.ops.aten.empty_like.default, (x,))
    kw = dict(kernel_idx=0, constant_args_idx=0, grid=[(1, 1, 1)], tma_descriptor_metadata={},
              kwargs={"x_ptr": x, "y_ptr": buf}, tensors_to_clone=["y_ptr"])
    hop = graph.call_function(functional, (), kw)
    graph.output((graph.call_function(operator.getitem, (hop, "y_ptr")),))
    gm = torch.fx.GraphModule({}, graph)
    before = gm.code
    monkeypatch.setenv("AIC_DISABLE_PASSES", "reinplace")
    assert backend.reinplace(gm) is gm
    monkeypatch.delenv("AIC_DISABLE_PASSES")
    candidate = backend.reinplace(gm)
    assert candidate is not gm and gm.code == before
    assert hop.target is functional and hop in gm.graph.nodes
    targets = [n.target for n in candidate.graph.nodes]
    assert mutation in targets and functional not in targets
    assert backend.reinplace(candidate) is candidate
