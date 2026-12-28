"""Verify tensor regions independently of target mapping or GPU availability."""

import operator
from dataclasses import replace
from importlib.util import find_spec

import pytest
import torch
from mlir import ir
from torch.fx.experimental.proxy_tensor import make_fx

from aic.core.dialects.compute import register_dialect
from aic.targets.nvgpu.linalg import read_linalg
from aic.fusion.generic import fuse_elementwise
from aic.targets.nvgpu.common.softmax import fuse_softmax
from aic.importer import import_fx

pytestmark = pytest.mark.skipif(find_spec("_aic_compute") is None, reason="build scripts/build_mlir.sh --compute-only")


def compare(graph, args):
    plain, shapes = import_fx(graph, args, strided=True)
    wrapped, actual = import_fx(graph, args, strided=True, compute_regions=True)
    assert shapes == actual and '"aic.compute"' not in plain
    with ir.Context() as ctx:
        register_dialect(ctx)
        register_dialect(ctx)
        assert not ctx.allow_unregistered_dialects
        module = ir.Module.parse(wrapped)
        assert module.operation.verify()
        printed = str(module)
    program = read_linalg(printed)
    assert replace(program, groups=[]) == read_linalg(plain)
    return program


def test_captured_input_and_group_invalidation(monkeypatch):
    monkeypatch.setenv("AIC_SOFTMAX", "1")
    args = (torch.empty(3, 5), torch.empty(5, 7))
    graph = make_fx(lambda x, w: (x @ w).softmax(-1))(*args)
    prog = compare(graph, args)
    mm, softmax = prog.groups
    assert (mm.kind, softmax.kind) == ("matmul", "softmax")
    assert mm.origin == "aten.mm.default"
    assert mm.stmts[-1] is prog.stmts[1]
    assert softmax.stmts[1].ins[0].array is mm.outputs[0]
    assert not mm.outputs[0].is_arg and softmax.outputs[0].is_arg
    fuse_softmax(prog)
    assert prog.groups == [mm]
    assert prog.stmts[-1].softmax


def test_batched_contraction():
    args = (torch.empty(2, 3, 5), torch.empty(2, 5, 7))
    prog = compare(make_fx(torch.bmm)(*args), args)
    assert prog.groups[0].origin == "aten.bmm.default"


def test_rms_result_order_and_additional_user(monkeypatch):
    monkeypatch.setenv("AIC_FUSE", "1")
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    pair = graph.call_function(torch.ops.aten._fused_rms_norm.default, (x, [7], None, 1e-6))
    y, rstd = (graph.call_function(operator.getitem, (pair, i)) for i in range(2))
    other = graph.call_function(torch.ops.aten.relu.default, (y,))
    graph.output((rstd, other, y))
    prog = compare(torch.fx.GraphModule({}, graph), [torch.empty(3, 7, dtype=torch.bfloat16)])
    group, activation = prog.groups
    assert activation.kind == "relu"
    assert group.kind == "rms_norm"
    assert [a.ssa for a in group.outputs] == ["%a3", "%a1"]
    assert [a.dtype for a in group.outputs] == ["bf16", "f32"]
    assert prog.stmts[-1].ins[0].array is group.outputs[0]
    fuse_elementwise(prog)
    assert prog.groups == [activation]  # only the rewritten RMS group is stale


def region(body, result="tensor<2xf32>"):
    return f''' %result = "aic.compute"() ({{
        {body}
        "aic.yield"(%x) : (tensor<2xf32>) -> ()
    }}) {{op_kind = "test", origin = "test"}} : () -> {result}'''


@pytest.mark.parametrize("body, result, message", [
    ("", "tensor<1xf32>", "yield types"),
    ("^bb0(%arg: f32):", "tensor<2xf32>", "without arguments"),
    (region("").replace("%result", "%inner"), "tensor<2xf32>", "nested compute"),
    ("%buf = memref.alloc() : memref<1xf32>", "tensor<2xf32>", "memory effect"),
])
def test_reject_invalid_regions(body, result, message):
    source = f"func.func @f(%x: tensor<2xf32>) {{ {region(body, result)} return }}"
    with ir.Context() as ctx:
        register_dialect(ctx)
        with pytest.raises(ir.MLIRError, match=message):
            ir.Module.parse(source)


@pytest.mark.parametrize("fn,kind,members", [
    (lambda x, y: torch.relu(x @ y + x), "matmul", ("matmul", "add", "relu")),
    (lambda x, y: (x * y).sum(-1).relu(), "sum", ("mul", "sum", "relu")),
    (lambda x, y: torch.abs(x + y).neg(), "elementwise", ("add", "abs", "neg")),
])
def test_iteration_rules(monkeypatch, fn, kind, members):
    monkeypatch.setenv("AIC_FUSE", "1")
    monkeypatch.setenv("AIC_COMPILE_MODE", "auto")
    args = (torch.rand(8, 8), torch.rand(8, 8))
    graph = make_fx(fn)(*args)
    text, _ = import_fx(graph, args, strided=True, compute_regions=True)
    fused = read_linalg(text, fuse_special=True)
    group, = fused.groups
    assert group.kind == kind
    assert tuple(k for k, _ in group.members) == members
    assert replace(fused, groups=[]) == replace(read_linalg(text), groups=[])


def test_broadcast_and_shared_output(monkeypatch):
    monkeypatch.setenv("AIC_FUSE", "1")
    args = (torch.rand(8, 8), torch.rand(8))

    def graph(x, b):
        t = x @ x
        return t, (t + b).relu()

    text, _ = import_fx(make_fx(graph)(*args), args, strided=True, compute_regions=True)
    groups = read_linalg(text, fuse_special=True).groups
    assert [g.kind for g in groups] == ["matmul", "elementwise"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("fn,kind", [
    (lambda x, b: torch.relu(x @ x + b), "matmul"),
    (lambda x, b: torch.relu((x + b).sum(-1)), "sum"),
    (lambda x, b: torch.abs(x + b).neg(), "elementwise"),
])
def test_poly_execution_with_groups(monkeypatch, fn, kind):
    from aic.backend import _compile

    monkeypatch.setenv("AIC_COMPUTE_REGIONS", "1")
    monkeypatch.setenv("AIC_COMPILE_MODE", "poly")
    monkeypatch.setenv("AIC_FUSE", "1")
    monkeypatch.setenv("AIC_MLIR_PRE", "0")
    args = (torch.ones(64, 64, device="cuda"), torch.arange(64, dtype=torch.float32, device="cuda"))
    gm = make_fx(lambda x, b: (fn(x, b),))(*args)
    text, _ = import_fx(gm, args, strided=True, compute_regions=True)
    group, = read_linalg(text, fuse_special=True).groups
    assert group.kind == kind and group.members
    run = _compile(gm, args)
    assert run is not None
    torch.testing.assert_close(run(*args)[0], fn(*args))
