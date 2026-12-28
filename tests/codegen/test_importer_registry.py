"""Check decorator registration and the FX driver's use of per-overload metadata."""
import pytest
import torch
import tests.ops.framework  # noqa: F401
from torch.fx.experimental.proxy_tensor import make_fx

from aic.importer import UnsupportedOp, import_fx, registry


def test_category_registration():
    for target in (torch.ops.aten.mm.default, torch.ops.aten.bmm.default):
        spec = registry.ATEN[target]
        assert registry.lookup(str(target)) is spec
        assert spec.tensors == 2 and not spec.typed
    assert registry.ATEN[torch.ops.aten.add.Tensor].scalar_rhs
    assert registry.ATEN[torch.ops.aten.add.Scalar].scalar_rhs
    assert registry.ATEN[torch.ops.fixture_fx.group_quant_ue8m0.default].typed


def test_duplicate_registration_is_atomic(monkeypatch):
    monkeypatch.setattr(registry, "ATEN", {})
    first, second = object(), object()

    @registry.lower(first)
    def fn(em, node, args):
        return args[0]

    with pytest.raises(ValueError, match="lowered twice"):
        registry.lower(second, first)(fn)
    with pytest.raises(ValueError, match="lowered twice"):
        registry.lower(second, second)(fn)
    assert list(registry.ATEN) == [first]
    assert registry.ATEN[first].fn is fn


def test_driver_applies_body_and_scalar_rhs():
    x = torch.randn(4, 8, dtype=torch.bfloat16)
    gm = make_fx(lambda a: torch.relu(a + 2.0))(x)
    text, shapes = import_fx(gm, [x])
    assert "arith.addf" in text and "arith.maximumf" in text
    assert tuple(shapes[0]) == tuple(x.shape)


def test_driver_rejects_untyped_half_mm():
    x = torch.randn(4, 4, dtype=torch.float16)
    with pytest.raises(UnsupportedOp, match="only float32"):
        import_fx(make_fx(torch.mm)(x, x), [x, x])


def test_math_bodies_keep_dialect_names():
    x = torch.rand(2, 4)
    gm = make_fx(lambda a: a.neg().abs().sqrt().rsqrt().log())(x)
    text, _ = import_fx(gm, [x])
    for op in ("arith.negf", "math.absf", "math.sqrt", "math.rsqrt", "math.log"):
        assert op in text


def test_deferred_binding_only_is_not_a_lowering(monkeypatch):
    import operator
    from aic import backend, policy

    monkeypatch.setattr(registry, "ATEN", {})
    monkeypatch.delenv("AIC_DISABLE_PASSES", raising=False)
    monkeypatch.setattr(backend, "_EAGER", False)

    @registry.register("aic_registry_test.pair.default", name="pair")
    def resolve(node):
        return lambda x: (x + 1, x + 2)

    assert registry.lookup(torch.neg) is None
    lib = torch.library.Library("aic_registry_test", "DEF")
    lib.define("pair(Tensor x) -> (Tensor, Tensor)")
    lib.define("pair.other(Tensor x) -> (Tensor, Tensor)")
    target = torch.ops.aic_registry_test.pair.default
    assert registry.lookup(target).bind is resolve
    assert registry.lookup(torch.ops.aic_registry_test.pair.other) is None
    assert registry.lowering(target) is None
    assert str(target) not in policy._resolve.__wrapped__("all", "")[0]

    graph = torch.fx.Graph()
    pair = graph.call_function(target, (graph.placeholder("x"),))
    first = graph.call_function(operator.getitem, (pair, 0))
    graph.output((first,))
    gm = torch.fx.GraphModule({}, graph)
    x = torch.ones(3)
    with pytest.raises(UnsupportedOp, match="pair"):
        import_fx(gm, [x])
    support = backend._AicSupport()
    assert not any(support.is_node_supported({}, n) for n in (pair, first))
    run = backend._fw_compiler(gm, [x])
    torch.testing.assert_close(run(x)[0], x + 1)
    monkeypatch.setenv("AIC_DISABLE_PASSES", "pair")
    assert backend._fw_compiler(gm, [x]) == gm.forward


def test_exact_names_and_objects_share_duplicate_check(monkeypatch):
    monkeypatch.setattr(registry, "ATEN", {})
    target = torch.ops.aten.add.Tensor
    fn = lambda node: None
    with pytest.raises(ValueError, match="namespace.op.overload"):
        registry.register("aten.add")(fn)
    with pytest.raises(ValueError, match="twice"):
        registry.register(target, str(target))(fn)
    assert not registry.ATEN
    registry.register(str(target))(fn)
    with pytest.raises(ValueError, match="twice"):
        registry.lower(torch.ops.aten.add.Scalar, target)(fn)
    assert list(registry.ATEN) == [str(target)]
    assert registry.lookup(target).bind is fn


@pytest.mark.parametrize("whole", [True, False])
def test_dual_capability_chooses_one_path(monkeypatch, whole):
    from aic import backend

    lower_relu = registry.lowering(torch.ops.aten.relu.default).fn
    monkeypatch.setattr(registry, "ATEN", {})
    monkeypatch.setattr(backend, "_EAGER", False)
    monkeypatch.delenv("AIC_DISABLE_PASSES", raising=False)
    events = []

    def resolve(node):
        events.append("bind")
        return torch.relu

    registry.lower("aten.relu.default", bind=resolve)(lower_relu)

    def compile_once(gm, args):
        events.append("compile")
        return gm.forward if whole else None

    monkeypatch.setattr(backend, "_compile", compile_once)
    x = torch.tensor([-1., 3.])
    gm = make_fx(lambda t: (torch.relu(t),))(x)
    assert registry.lowering(torch.ops.aten.relu.default).fn is lower_relu
    assert "arith.maximumf" in import_fx(gm, [x])[0]
    run = backend._fw_compiler(gm, [x])
    torch.testing.assert_close(run(x)[0], torch.relu(x))
    assert events == (["compile"] if whole else ["compile", "bind"])


def test_binding_may_import_more_lowerings(monkeypatch):
    monkeypatch.setattr(registry, "ATEN", {})
    monkeypatch.delenv("AIC_DISABLE_PASSES", raising=False)
    graph = torch.fx.Graph()
    call = graph.call_function(torch.neg, (graph.placeholder("x"),))
    graph.output((call,))
    gm = torch.fx.GraphModule({}, graph)

    @registry.register(torch.neg)
    def resolve(node):
        from aic.importer.unary import _relu
        registry.lower(torch.ops.aten.relu.default, body=True)(_relu)
        return torch.neg

    assert registry.module_bindings(gm) == {call: torch.neg}
    assert registry.lowering(torch.ops.aten.relu.default) is not None
