"""Composition boundaries, broadcast maps, scalar precision and reduction tags."""

from unittest.mock import patch

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from aic.core.dialects import arith
from aic.targets.nvgpu.program import GpuProgram
from aic.targets.nvgpu.linalg import read_linalg
from aic.targets.nvgpu.common.softmax import fuse_softmax
from aic.importer import UnsupportedOp, import_fx
from aic.importer.compute import pointwise, reduce_mean
from aic.importer.registry import ATEN, lower


def graph_for(target, *args, **kwargs):
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    graph.output((graph.call_function(target, (x, *args), kwargs),))
    return torch.fx.GraphModule({}, graph)


def operations(stmt):
    # MLIR may hoist constants to the enclosing function.
    return [op[1] for op in stmt.body if op[1] != "arith.constant"]


def center_scale(x, w):
    return (x - x.mean(-1, keepdim=True)) * w


def center_scale_ir(x, w):
    """Exercise the public helpers on a new formula without changing the production registry."""
    graph = torch.fx.Graph()
    inputs = graph.placeholder("x"), graph.placeholder("w")
    graph.output((graph.call_function(center_scale, inputs),))
    with patch.dict(ATEN):
        @lower(center_scale, tensors=2, typed=False)
        def emit(em, node, args):
            x, w = args
            mean = reduce_mean(em, x, [-1], keepdim=True)
            return pointwise(em, lambda b, v, m, gain: arith.mulf(b, arith.subf(b, v, m), gain), x, mean, w)

        return import_fx(torch.fx.GraphModule({}, graph), [x, w], strided=True)


def test_center_scale_broadcast():
    text, shapes = center_scale_ir(torch.empty(3, 17), torch.empty(17))
    assert center_scale not in ATEN
    assert shapes == [[3, 17]]
    fill, total, mean, output = read_linalg(text).stmts
    assert total.out.dims == [0, ("c", 0)]
    assert [op.dims for op in output.ins] == [[0, 1], [0, ("c", 0)], [1]]
    assert operations(output) == ["arith.subf", "arith.mulf"]
    with pytest.raises(UnsupportedOp, match="broadcast"):
        center_scale_ir(torch.empty(3, 17), torch.empty(16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_center_scale_cuda():
    x = torch.linspace(-2, 2, 7 * 129, device="cuda").reshape(7, 129)
    w = torch.linspace(0.5, 1.5, 129, device="cuda")
    program = GpuProgram(*center_scale_ir(x, w))
    torch.testing.assert_close(program(x, w)[0], center_scale(x, w))


def test_rms_keywords_and_rounding():
    gm = torch.fx.symbolic_trace(
        lambda x, w: torch.ops.aten.rms_norm.default(input=x, normalized_shape=[5], weight=w, eps=1e-6))
    x = torch.ones(3, 5, dtype=torch.bfloat16)
    text, shapes = import_fx(gm, [x, torch.ones(5)])
    assert shapes == [[3, 5]]
    assert text.count("arith.truncf") == 1
    square, fill, total, inverse, output = read_linalg(text).stmts
    assert len(square.ins) == 1
    assert operations(square) == ["arith.extf", "arith.mulf"]
    assert operations(inverse) == ["arith.divf", "arith.addf", "math.rsqrt"]
    assert operations(output)[-3:] == ["arith.mulf", "arith.mulf", "arith.truncf"]


@pytest.mark.parametrize("eps", [float("nan"), float("inf"), 1e40])
def test_rms_reject_invalid_epsilon(eps):
    gm = graph_for(torch.ops.aten.rms_norm.default, [5], eps=eps)
    with pytest.raises(UnsupportedOp, match="epsilon"):
        import_fx(gm, [torch.ones(3, 5)])


@pytest.mark.parametrize("axis, prefix", [(-1, "softmax"), (0, "softmax0")])
def test_softmax_formula_and_fusion(monkeypatch, axis, prefix):
    monkeypatch.setenv("AIC_SOFTMAX", "1")
    x = torch.ones(7, 127)
    text, _ = import_fx(make_fx(lambda v: v.softmax(axis))(x), [x])
    prog = read_linalg(text)
    tagged = [st for st in prog.stmts if getattr(st, "tag", None)]
    assert [st.tag.split(":")[:2] for st in tagged] == [[prefix, role] for role in ("max", "exp", "sum", "div")]
    assert len({st.tag.split(":")[-1] for st in tagged}) == 1
    maximum, exp, total, div = tagged
    assert operations(exp) == ["arith.subf", "arith.mulf", "math.exp2"]
    assert exp.ins[1].array is maximum.out.array
    assert total.ins[0].array is exp.out.array is div.ins[0].array
    assert div.ins[1].array is total.out.array
    fuse_softmax(prog)
    assert len(prog.stmts) == (1 if axis == -1 else 6)
    assert bool(getattr(prog.stmts[0], "softmax", False)) == (axis == -1)


@pytest.mark.parametrize("axis, promote", [(2, False), (-1, True)])
def test_softmax_rejections(axis, promote):
    gm = graph_for(torch.ops.aten._softmax.default, axis, promote)
    with pytest.raises(UnsupportedOp, match="softmax"):
        import_fx(gm, [torch.ones(7, 127)])


@pytest.mark.parametrize("dims", [[0, -2], [2]])
def test_reject_ambiguous_mean_axes(dims):
    with pytest.raises(UnsupportedOp, match="axes"):
        import_fx(graph_for(torch.ops.aten.mean.dim, dims), [torch.ones(3, 5)])


def test_mean_keywords_and_dtype():
    x = torch.ones(3, 5)
    graph = torch.fx.Graph()
    arg = graph.placeholder("x")
    mean = graph.call_function(torch.ops.aten.mean.dim, (), {"self": arg, "dim": [-1], "keepdim": True})
    graph.output((mean,))
    text, shapes = import_fx(torch.fx.GraphModule({}, graph), [x])
    assert shapes == [[3, 1]]
    assert operations(read_linalg(text).stmts[-1]) == ["arith.divf"]
    with pytest.raises(UnsupportedOp, match="dtype"):
        import_fx(graph_for(torch.ops.aten.mean.dim, [-1], dtype=torch.float64), [x])
