"""Discovery, bounded requests, trusted imports and original-call boundaries."""
from importlib.util import find_spec
from unittest.mock import patch

import pytest
import torch
from mlir import ir
from torch.fx.experimental.proxy_tensor import make_fx

from aic import backend
from aic.targets.nvgpu.matmul import direct as matmul_direct
from aic.core.dialects.compute import register_dialect
from aic.targets.nvgpu.linalg import read_linalg
from aic.fusion.axis import AxisRelation, relation
from aic.fusion.common import FusionContext
from aic.fusion.driver import FusionRequest, discover, select
from aic.fusion.registry import registry
from aic.importer import import_fx
from aic.importer.driver import ImportTrace

pytestmark = pytest.mark.skipif(find_spec("_aic_compute") is None, reason="requires compute dialect")


@pytest.fixture(autouse=True)
def enable(monkeypatch):
    monkeypatch.setenv("AIC_FUSE", "1")
    monkeypatch.setenv("AIC_MLIR_PRE", "0")
    monkeypatch.setenv("AIC_COMPILE_MODE", "auto")


def example():
    args = (torch.ones(12), torch.ones(8, 4), torch.ones(4, 12))
    gm = make_fx(lambda b, x, w: (torch.addmm(b, x, w) + b).relu())(*args)
    trace = ImportTrace()
    text, _ = import_fx(gm, args, compute_regions=True, strided=True, trace=trace)
    return text, trace, args


def test_competing_candidates_and_extension():
    text, trace, _ = example()
    short = FusionRequest("addmm", (0, 1))
    program = read_linalg(text, fuse_special=True, trace=trace, request=short)
    assert [len(g.children) for g in program.groups] == [2, 0]
    first, = trace.candidates
    assert program.groups[0].children[0].attr("family") == "contraction"
    full = FusionRequest.combine("addmm", first, 2)
    result, = read_linalg(text, fuse_special=True, trace=trace, request=full).groups
    assert [r.kind for r in result.children] == ["addmm", "add", "relu"]
    with ir.Context() as context:
        register_dialect(context)
        ctx = FusionContext(ir.Module.parse(text))
        alternatives = list(discover(ctx, registry))
        assert not ctx.claimed
        assert [c.positions for c in alternatives] == [(0, 1, 2), (1, 2)]
        assert select(ctx, alternatives) == (alternatives[0],)


@pytest.mark.parametrize("request_kind,positions", [
    ("mla_qnorm", None), ("addmm", (0, 2)), ("addmm", (0, 1, 1)), ("addmm", (-1, 0)),
    ("addmm", (0, 1, 3)), ("addmm", (1, 0)), ("addmm", (0,)),
])
def test_request_does_not_authorize_an_unverified_group(request_kind, positions):
    text, trace, _ = example()
    request = FusionRequest(request_kind, positions)
    assert read_linalg(text, fuse_special=True, trace=trace, request=request) == read_linalg(text)
    assert not trace.chains and not trace.candidates


@pytest.mark.parametrize("family,source,target,expected", [
    ("elementwise", [4, 7], [4, 7], AxisRelation.IDENTITY),
    ("elementwise", [7], [4, 7], AxisRelation.BROADCAST),
    ("elementwise", [4], [4, 7], AxisRelation.UNKNOWN),
    ("elementwise", [-1], [-1], AxisRelation.UNKNOWN),
    ("transform", [4, 4], [4, 4], AxisRelation.TRANSFORM),
    ("gather", [4, 4], [4, 4], AxisRelation.INDIRECT),
    ("reduction", [4, 4], [4], AxisRelation.REDUCE),
    ("opaque", [4], [4], AxisRelation.UNKNOWN),
])
def test_logical_edges(family, source, target, expected):
    assert relation(source, target, family) == expected


def test_compute_domain_must_not_expand():
    args = (torch.ones(1, 4), torch.ones(4, 12), torch.ones(8, 12))
    gm = make_fx(lambda x, w, y: (x @ w + y).relu())(*args)
    text, _ = import_fx(gm, args, compute_regions=True)
    groups = read_linalg(text, fuse_special=True).groups
    assert [g.kind for g in groups] == ["matmul", "elementwise"]


def test_module_request_validates_argument_roles():
    from aic.importer.mla.decode import graph

    args = [torch.ones(2, 4096, device="meta", dtype=torch.bfloat16)] * 2
    gm = graph("mla_gatequant")
    with patch("aic.importer.import_fx", side_effect=AssertionError("unexpected reference lowering")):
        program, _ = backend.import_fused(gm, args, "mla_gatequant")
        assert program.groups[0].kind == "mla_gatequant"
        gate = next(n for n in gm.graph.nodes if n.op == "call_function")
        gate.args = gate.args[::-1]
        rejected, _ = backend.import_fused(gm, args, "mla_gatequant")
        assert all(not g.members for g in rejected.groups)


def test_explicit_hca_checks_epsilon():
    from aic.importer.hca.input import graph

    args = [torch.empty(16, 512, device="meta", dtype=torch.bfloat16), torch.empty(1, 64, device="meta")]
    gm = graph("hca_qprep")
    prog, _ = backend.import_fused(gm, args, "hca_qprep")
    assert prog.groups[0].kind == "hca_qprep"
    inv = next(n for n in gm.graph.nodes if n.op == "call_function")
    inv.args = inv.args[0], 1e-4
    prog, _ = backend.import_fused(gm, args, "hca_qprep")
    assert all(not g.members for g in prog.groups)


def test_imported_gemm_needs_no_body_match(monkeypatch):
    from aic.targets.nvgpu import direct

    text, trace, args = example()
    program = read_linalg(text, fuse_special=True, trace=trace)
    monkeypatch.setenv("AIC_EPILOGUE", "1")
    with patch("aic.core.contraction.match_contraction", side_effect=AssertionError("unexpected re-match")), \
            patch.object(matmul_direct, "_epilogue", return_value="accepted") as emit:
        assert direct.compile_direct(program, args, imported_group=trace.imported_group) == "accepted"
        assert emit.call_args.args[2] == (1, 2, 0)
    edited = text.replace("arith.constant 0.0", "arith.constant 1.0")
    assert text != edited
    original = trace.imported_group
    changed = read_linalg(edited, fuse_special=True, trace=trace)
    assert trace.imported_group is None and not trace.candidates
    with patch.object(matmul_direct, "_epilogue", side_effect=AssertionError("nonzero seed")):
        assert direct.compile_direct(changed, args, imported_group=original) is None


def test_direct_rejects_changed_program_and_relabelled_trace():
    from aic.targets.nvgpu import direct
    from aic.core.semantics import current_selection

    text, trace, args = example()
    p = read_linalg(text, fuse_special=True, trace=trace)
    assert current_selection(p, imported=True)
    product = next(s for s in p.stmts if "reduction" in s.iters)
    product.ins[0].dims.reverse()
    assert not current_selection(p)
    assert direct.compile_direct(p, args, imported_group=trace.imported_group) is None
    trace.text = text.replace("arith.constant 0.0", "arith.constant 1.0")
    read_linalg(trace.text, fuse_special=True, trace=trace)
    assert trace.imported_group is None
