"""Full-function ABI and fallback contracts for MLA decode."""
from unittest.mock import Mock

import pytest
import torch

from aic.targets.nvgpu.linalg import read_linalg
from aic.importer import import_fx
from aic.importer.mla.decode import graph
from aic.module.mla import mla_ops


@pytest.fixture(params=["mla_qnorm", "mla_knorm", "mla_rope", "mla_gatequant", "mla_postmix_gate_quant", "mla_mix_outputs"])
def case(request, monkeypatch):
    monkeypatch.setenv("AIC_FUSE", "1")
    monkeypatch.delenv("AIC_MLIR_PRE", raising=False)
    monkeypatch.delenv("AIC_COMPILE_MODE", raising=False)
    kind = request.param
    shapes = {"mla_qnorm": [(2, 1024), (1024,)], "mla_knorm": [(2, 512), (512,)],
              "mla_rope": [(2, 16, 64), (2, 1, 64), (64, 64), (2,)],
              "mla_mix_outputs": [(16, 64), (2, 64, 256), (2, 4096)],
              "mla_postmix_gate_quant": [(16, 64), (64, 2, 256), (2, 4096)],
              "mla_gatequant": [(2, 4096)] * 2}[kind]
    types = [torch.bfloat16, torch.bfloat16, torch.float32, torch.int64]
    if kind in ("mla_postmix_gate_quant", "mla_mix_outputs"):
        types[2] = torch.bfloat16
    args = [torch.empty(shape, device="meta", dtype=t) for shape, t in zip(shapes, types)]
    return kind, graph(kind, 1e-6), args


def matches(kind, gm, args, *, regions=True, mutate=False):
    text, _ = import_fx(gm, args, strided=True, compute_regions=regions)
    if mutate:
        assert "arith.mulf" in text
        text = text.replace("arith.mulf", "arith.addf", 1)
    p = read_linalg(text, fuse_special=True)
    return (len(p.groups) == 1 and p.groups[0].kind == kind and bool(p.groups[0].members)
            and p.groups[0].stmts == tuple(p.stmts))


def test_exact(case, monkeypatch):
    assert matches(*case)
    assert not matches(*case, mutate=True)
    assert not matches(*case, regions=False)
    monkeypatch.setenv("AIC_FUSE", "0")
    assert not matches(*case)


def test_extra_consumer(case):
    kind, gm, args = case
    root = next(n for n in gm.graph.nodes if n.op == "call_function")
    output = next(n for n in gm.graph.nodes if n.op == "output")
    with gm.graph.inserting_before(output):
        extra = gm.graph.call_function(torch.ops.aten.neg.default, (root,))
    output.args = ((output.args[0], extra),)
    assert not matches(kind, gm, args)


def test_missing_or_reordered_outputs(case):
    kind, gm, args = case
    output = next(n for n in gm.graph.nodes if n.op == "output")
    result = output.args[0]
    with gm.graph.inserting_before(output):
        if kind == "mla_knorm":
            output.args = ((result, result),)
        else:
            import operator
            codes = gm.graph.call_function(operator.getitem, (result, 0))
            scales = gm.graph.call_function(operator.getitem, (result, 1))
            output.args = ((scales, codes),)
            assert not matches(kind, gm, args)
            output.args = ((codes,),)
    assert not matches(kind, gm, args)


def test_fallback_before_write_only(monkeypatch):
    monkeypatch.delenv("AIC_MLA_STRICT", raising=False)
    op = Mock()
    monkeypatch.setattr(mla_ops, "_kernel", lambda *a: op)
    original = Mock()
    q = torch.empty(1)
    op.bind.side_effect = ValueError()
    mla_ops._rotate({"rope"}, True, q, q, q, q, original)
    original.assert_called_once_with(q, q, q)
    op.run.assert_not_called()
    op.bind.side_effect = None
    op.run.side_effect = ValueError("after launch")
    with pytest.raises(ValueError, match="after launch"):
        mla_ops._rotate({"rope"}, True, q, q, q, q, original)
    assert original.call_count == 1


def test_explicit_module_call(case):
    from aic.backend import import_fused

    kind, gm, args = case
    program, _ = import_fused(gm, args, kind)
    group, = program.groups
    assert group.kind == kind and group.members and group.stmts == tuple(program.stmts)
