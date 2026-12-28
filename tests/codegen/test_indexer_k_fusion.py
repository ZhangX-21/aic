"""Offline SSA, precision, fallback and provenance tests for the MLA Indexer K P0 rule."""
from importlib.util import find_spec

import pytest
import torch

from aic.importer.norm import layer_norm_fp32
from aic.importer.quant import rowwise_fp8_quant
from aic.importer.rope import rope_neox
from aic.importer.transform import hadamard128
from aic.core.errors import LinalgUnsupported
from aic.targets.nvgpu.linalg import read_linalg
from aic.fusion.special.indexer_k import KINDS
from aic.importer import import_fx
from aic.module.mla.indexer_k import prepare_graph
from aic.targets.nvgpu.poly import build_gpu_module

torch.fx.wrap("rowwise_fp8_quant")


pytestmark = pytest.mark.skipif(find_spec("_aic_compute") is None, reason="build scripts/build_mlir.sh --compute-only")


@pytest.fixture(autouse=True)
def defaults(monkeypatch):
    monkeypatch.setenv("AIC_FUSE", "1")
    monkeypatch.setenv("AIC_COMPILE_MODE", "auto")
    monkeypatch.setenv("AIC_MLIR_PRE", "0")


def inputs(m=2):
    return (torch.zeros(m, 192, dtype=torch.bfloat16)[:, :128], torch.ones(128), torch.zeros(128),
            torch.ones(128, 64), torch.arange(m))


def lower(gm, m=2):
    return import_fx(gm, inputs(m), strided=True, compute_regions=True)[0]


def test_standalone_quant_rejects_generic_fp8_before_codegen():
    x = torch.randn(6, 128)
    gm = torch.fx.symbolic_trace(lambda x: rowwise_fp8_quant(x))
    text, shapes = import_fx(gm, [x], strided=True, compute_regions=True)
    assert shapes == [[6, 128], [6]]
    program = read_linalg(text, fuse_special=True)
    with pytest.raises(LinalgUnsupported, match="E4M3 conversion"):
        build_gpu_module(program)
    assert program == read_linalg(text)


def test_independent_ops_and_merged_region(tmp_path):
    gm = prepare_graph(1e-6)
    text = lower(gm)
    separate = read_linalg(text)
    assert read_linalg(text, fuse_special=True, chip="sm_80").groups[0].kind == "indexer_k_prepare"
    assert read_linalg(text, fuse_special=True, chip="sm_103a").groups[0].kind == "indexer_k_prepare"
    assert tuple(g.kind for g in separate.groups) == KINDS
    norm, rope, hadamard, quant = separate.groups
    assert rope.stmts[0].captures[0].ssa == "%a3"
    assert rope.stmts[0].captures[1] is norm.outputs[0]
    assert all(s.captures[0] is s.ins[0].array for s in hadamard.stmts[:-1])
    assert [a.ssa for a in quant.outputs] == ["%a5", "%a6"]
    with pytest.raises(LinalgUnsupported, match="non-affine"):
        build_gpu_module(separate)
    fused = read_linalg(text, fuse_special=True, dump_dir=tmp_path)
    group, = fused.groups
    assert group.kind == "indexer_k_prepare"
    assert group.members == tuple((g.kind, g.origin) for g in separate.groups)
    assert tuple(fused.stmts) == group.stmts
    assert [v.ssa for v in group.outputs] == ["%a5", "%a6"]
    merged = (tmp_path / "1_fused.mlir").read_text()
    assert merged.count('"aic.compute"') == merged.count('"aic.yield"') == 1
    assert merged.count("tensor.extract ") == 10
    assert "arith.truncf" in merged and "f8E4M3FN" in merged
    assert not read_linalg(merged).groups[0].members  # the label alone grants no specialization


@pytest.mark.parametrize("mode", ["extra_user", "rounding", "swapped", "binding", "formula", "poly", "disabled"])
def test_refuse_without_partial_rewrite(mode, monkeypatch):
    gm = prepare_graph(1e-6)
    nodes = list(gm.graph.nodes)
    output = nodes[-1]
    if mode == "extra_user":
        rope = next(n for n in nodes if n.target == rope_neox)
        output.args = ((*output.args[0], rope),)
    if mode == "rounding":
        h = next(n for n in nodes if n.target == hadamard128)
        h.args = (h.args[0], False)
    if mode == "binding":
        norm = next(n for n in nodes if n.target == layer_norm_fp32)
        key, w, b, eps = norm.args
        norm.args = key, b, w, eps
    if mode == "swapped":
        output.args = (output.args[0][::-1],)
    if mode == "disabled":
        monkeypatch.setenv("AIC_FUSE", "0")
    if mode == "poly":
        monkeypatch.setenv("AIC_COMPILE_MODE", "poly")
    text = lower(gm)
    if mode == "formula":
        text = text.replace("arith.subf", "arith.addf", 1)
    assert read_linalg(text, fuse_special=True) == read_linalg(text)


@pytest.mark.parametrize("m,stride,eps", [(8, 192, 1e-6), (9, 192, 1e-6), (128, 192, 1e-6),
                                          (1024, 192, 1e-6), (4, 130, 1e-6), (4, 192, 2.0)])
def test_semantic_match_is_independent_of_schedule(m, stride, eps):
    from aic.problems.mla.indexer_k import IndexerKProblem
    from aic.sched.nvgpu.sm100.mla.indexer_k import supports_indexer_k

    key = torch.empty_strided((m, 128), (stride, 1), dtype=torch.bfloat16)
    text, _ = import_fx(prepare_graph(eps), (key, *inputs(m)[1:]), strided=True, compute_regions=True)
    group, = read_linalg(text, fuse_special=True).groups
    assert group.kind == "indexer_k_prepare" and len(group.members) == 4
    assert supports_indexer_k(IndexerKProblem(m, stride, 64, eps)) == (m == 8)


def test_import_trace_is_scoped_to_original_ir(monkeypatch):
    from aic.importer import replay
    from aic.importer.driver import ImportTrace

    graph = prepare_graph(1e-6)
    trace = ImportTrace()
    text, _ = import_fx(graph, inputs(), strided=True, compute_regions=True, trace=trace)
    with monkeypatch.context() as patch:
        def reject(*args):
            raise AssertionError("unexpected meta import")
        patch.setattr(replay, "indexer_source", reject)
        group, = read_linalg(text, fuse_special=True, trace=trace).groups
        assert group.kind == "indexer_k_prepare"
    edited = text.replace("arith.subf", "arith.addf", 1)
    assert read_linalg(edited, fuse_special=True, trace=trace) == read_linalg(edited)


def test_import_trace_rejects_swapped_roles():
    from aic.importer.driver import ImportTrace

    gm = prepare_graph(1e-6)
    norm = next(n for n in gm.graph.nodes if n.target == layer_norm_fp32)
    x, w, b, eps = norm.args
    norm.args = x, b, w, eps
    trace = ImportTrace()
    text, _ = import_fx(gm, inputs(), strided=True, compute_regions=True, trace=trace)
    assert read_linalg(text, fuse_special=True, trace=trace) == read_linalg(text)


@pytest.mark.parametrize("query", [False, True])
@pytest.mark.parametrize("trusted", [False, True])
def test_indexer_binding_requires_original_layout(query, trusted):
    from aic.targets.nvgpu.sm100.mla.indexer import _indexer_abi
    from aic.importer.driver import ImportTrace
    from aic.importer.mla.decode import prepare_q_graph

    key, weight, bias, table, pos = inputs()
    if query:
        args = [torch.zeros(2, 64, 128).bfloat16(), table, pos, key[:, :64]]
        graph, kind = prepare_q_graph(0.01), "indexer_q_prepare"
    else:
        args = [key, weight, bias, table, pos]
        graph, kind = prepare_graph(1e-6), "indexer_k_prepare"
    trace = ImportTrace() if trusted else None
    text, _ = import_fx(graph, args, strided=True, compute_regions=True, trace=trace)
    program = read_linalg(text, fuse_special=True, trace=trace)
    assert _indexer_abi(program, args, kind)
    strided = 3 if query else 0
    changed = args.copy()
    changed[strided] = args[strided].contiguous()
    assert not _indexer_abi(program, changed, kind)
    for value in (pos.int(), pos[:1], table):
        changed = args.copy()
        changed[2 if query else 4] = value
        assert not _indexer_abi(program, changed, kind)
    changed = text.replace('aic.factor = "0.01"', 'aic.factor = "0.02"') if query else text.replace(
        'aic.epsilon = "1e-06"', 'aic.epsilon = "1e-05"')
    assert text != changed
    assert read_linalg(changed, fuse_special=True, trace=trace) == read_linalg(changed)
