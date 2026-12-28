"""Exercise selection independently of the SM100 implementation."""
from importlib.util import find_spec

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from aic.targets.nvgpu.linalg import read_linalg
from aic.fusion import driver
from aic.fusion.registry import Priority, Registry
from aic.importer import import_fx

pytestmark = pytest.mark.skipif(find_spec("_aic_compute") is None, reason="build the compute dialect")


@pytest.fixture
def rules(monkeypatch):
    registry = Registry()
    monkeypatch.setattr(driver, "registry", registry)
    monkeypatch.setenv("AIC_FUSE", "1")
    monkeypatch.setenv("AIC_MLIR_PRE", "0")
    monkeypatch.setenv("AIC_COMPILE_MODE", "auto")
    monkeypatch.setenv("AIC_SOFTMAX", "1")
    return registry


def graph(fn):
    x = torch.zeros(4, 4)
    return import_fx(make_fx(fn)(x), [x], strided=True, compute_regions=True)[0]


def pair(root, ctx):
    chain = ctx.match_chain(root, "softmax")
    if chain:
        assert root in ctx.producers(chain[-1])
    return chain


def test_duplicate_and_invalid_selector(rules):
    register = rules.register(priority=Priority.SPECIAL, root="matmul", kind="test")
    register(pair)
    with pytest.raises(ValueError, match="duplicate"):
        register(pair)
    with pytest.raises(ValueError, match="exactly one"):
        rules.register(priority=Priority.COMPUTE, root="matmul", root_kind="contraction")


def test_multi_group_and_conflicts(rules):
    calls = []

    def reject(chain, ctx):
        calls.append("rejected")
        return False

    def middle(root, ctx):
        assert not ctx.consumers(root)
        calls.append("middle")

    rules.register(priority=Priority.COMPUTE, root_kind="contraction")(middle)
    rules.register(priority=Priority.SPECIAL, root="matmul", kind="no_plan", can_schedule=reject)(pair)
    rules.register(priority=Priority.SPECIAL, root="matmul", kind="slow", is_profitable=reject)(pair)
    rules.register(priority=Priority.SPECIAL, root_kind="contraction", kind="selected")(pair)
    text = graph(lambda x: ((x @ x).softmax(-1), x @ x, (x @ x).softmax(-1)))
    prog = read_linalg(text, fuse_special=True)
    assert [g.kind for g in prog.groups] == ["selected", "matmul", "selected"]
    assert [len(g.members) for g in prog.groups] == [2, 0, 2]
    assert [g.outputs[0].ssa for g in prog.groups] == ["%a1", "%a2", "%a3"]
    assert calls == ["rejected"] * 4 + ["middle"]


def test_external_user_and_root_protection(rules):
    rules.register(priority=Priority.COMPUTE, root_kind="contraction")(pair)
    text = graph(lambda x: (x @ x).softmax(-1))
    assert read_linalg(text, fuse_special=True) == read_linalg(text)
    rules.register(priority=Priority.SPECIAL, root="matmul", kind="pair")(pair)

    def shared(x):
        y = x @ x
        return y, y.softmax(-1)

    text = graph(shared)
    assert read_linalg(text, fuse_special=True) == read_linalg(text)


def test_optional_prefix_registration_is_atomic(rules):
    options = dict(priority=Priority.SPECIAL, pattern=("head", "norm"), kind="tail")
    rules.register(**options)(lambda groups, ctx: True)
    with pytest.raises(ValueError, match="duplicate"):
        rules.register(**options, optional_prefix=("post",))(lambda groups, ctx: True)
    assert not list(rules.lookup(Priority.SPECIAL, "post", None))
    for invalid in ((), "post", ("",), ("head",)):
        with pytest.raises(ValueError, match="optional_prefix"):
            rules.register(**options, optional_prefix=invalid)


def test_optional_prefix_is_one_unit(rules):
    rules.register(priority=Priority.SPECIAL, pattern=("head", "norm"), optional_prefix=("a", "b"),
                   kind="tail")(lambda groups, ctx: True)
    def patterns(root):
        return [(rule.kind, rule.pattern) for rule in rules.lookup(Priority.SPECIAL, root, None)]

    assert patterns("a") == [("tail", ("a", "b", "head", "norm"))]
    assert not patterns("b")
    assert patterns("head") == [("tail", ("head", "norm"))]
