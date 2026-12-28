"""Region contract, local grouping and backend fallback for the second EB pattern."""
from importlib.util import find_spec

import pytest
import torch

from aic.importer.transform import hadamard128
from aic.core.implementations import ImplementationRegistry
from aic.targets.nvgpu.linalg import read_linalg
from aic.importer import import_fx
from aic.module.mla.indexer_k import indexer_k_prepare
from aic.module.mla.indexer_q import indexer_q_prepare, prepare_q_graph

torch.fx.wrap("hadamard128")


def test_binding_order_and_failures():
    registry = ImplementationRegistry()
    key = dict(backend="nvgpu", route="direct")
    called = []

    @registry.register("example", **key, priority=1)
    def bind():
        return lambda: called.append("run")

    @registry.register("example", **key)
    def decline():
        called.append("decline")

    with pytest.raises(ValueError, match="duplicate"):
        registry.register("example", **key)(bind)
    assert registry.bind("missing", **key) is None
    assert registry.bind("example", backend="nvgpu", route="paged_store") is None
    run = registry.bind("example", **key)
    assert called == ["decline"]
    run()
    assert called == ["decline", "run"]

    @registry.register("example", **key, priority=-1)
    def fail():
        raise RuntimeError("binding failed")

    with pytest.raises(RuntimeError, match="binding failed"):
        registry.bind("example", **key)


@pytest.fixture
def inputs(monkeypatch):
    if find_spec("_aic_compute") is None:
        pytest.skip("build the compute dialect")
    monkeypatch.setenv("AIC_FUSE", "1")
    monkeypatch.setenv("AIC_COMPILE_MODE", "auto")
    monkeypatch.setenv("AIC_MLIR_PRE", "0")
    return (torch.zeros(9, 64, 128, dtype=torch.bfloat16), torch.ones(9, 64, dtype=torch.bfloat16),
            torch.ones(64, 64), torch.arange(9))


def test_query_contract(inputs):
    q, w, f, p = inputs
    text, shapes = import_fx(prepare_q_graph(0.01), (q, f, p, w), strided=True, compute_regions=True)
    assert shapes == [[9, 64, 128], [9, 64, 1]]
    group, = read_linalg(text, fuse_special=True).groups
    assert group.kind == "indexer_q_prepare" and len(group.members) == 3
    for original, replacement in [('aic.rounding = "fp32"', 'aic.rounding = "bf16"'),
                                  ("arith.mulf", "arith.addf")]:
        changed = text.replace(original, replacement, 1)
        assert changed != text
        assert read_linalg(changed, fuse_special=True) == read_linalg(changed)


@pytest.mark.parametrize("trusted", [False, True])
def test_disjoint_indexers(inputs, trusted):
    from aic.importer.driver import ImportTrace
    from aic.targets.nvgpu.direct import compile_direct

    def both(q, w, f, p, key, gain, bias):
        return (*indexer_q_prepare(q, w, f, p, 0.01), *indexer_k_prepare(key, gain, bias, f, p, 1e-6))

    args = (*inputs, torch.zeros(9, 128, dtype=torch.bfloat16), torch.ones(128), torch.zeros(128))
    trace = ImportTrace() if trusted else None
    text, _ = import_fx(torch.fx.symbolic_trace(both), args, strided=True, compute_regions=True, trace=trace)
    program = read_linalg(text, fuse_special=True, trace=trace)
    assert [g.kind for g in program.groups] == ["indexer_q_prepare", "indexer_k_prepare"]
    assert compile_direct(program, args) is None
    changed = text.replace("arith.subf", "arith.addf", 1)
    assert [g.kind for g in read_linalg(changed, fuse_special=True, trace=trace).groups] == [
        "indexer_q_prepare", "layer_norm", "rope_neox", "hadamard", "rowwise_fp8_quant"]


def test_single_region_dispatch(inputs, monkeypatch):
    from aic.targets.nvgpu import direct

    registry = ImplementationRegistry()
    monkeypatch.setattr(direct, "implementations", registry)
    x = torch.ones(4, 128)
    graph = torch.fx.symbolic_trace(lambda x: hadamard128(x, False))
    text, _ = import_fx(graph, [x], strided=True, compute_regions=True)
    program = read_linalg(text, fuse_special=True)
    assert not program.groups[0].members

    @registry.register("hadamard", backend="nvgpu", route="direct")
    def bind(program, inputs, dump_dir):
        assert program.groups[0].origin == "aic.importer.transform.hadamard128"
        return graph.forward

    assert direct.compile_direct(program, [x]) == graph.forward
    assert direct.compile_direct(program, [x], page=64) is None


def test_atomic_selection_does_not_bind_generic_candidates():
    registry = ImplementationRegistry()
    options = dict(backend="nvgpu", route="direct")
    calls = []

    @registry.register("fused", **options, supports=lambda: False)
    def unsupported():
        pytest.fail("unsupported implementation bound")

    @registry.register("fused", **options, admit=lambda: False)
    def slower():
        pytest.fail("unprofitable implementation bound")

    @registry.register(None, **options)
    def generic():
        calls.append("generic")
        return lambda: None

    assert registry.bind("fused", exact=True, **options) is None
    assert not calls
    assert callable(registry.bind("fused", **options))
    assert calls == ["generic"]
