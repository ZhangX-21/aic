"""RMSNorm and Matmul share one Linalg program before Direct or Poly selection."""

import operator
from unittest.mock import patch

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from aic import backend
from aic.targets.nvgpu.matmul import direct as matmul_direct
from aic.targets.nvgpu import direct
from aic.core.linalg import Program
from aic.targets.nvgpu import linalg, poly
from aic.fusion.matmul import match_standalone_matmul
from aic.importer import UnsupportedOp, import_fx


def rms_graph(normalized, *, fused=True, weight=True, eps=None, results=(0,)):
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    w = graph.placeholder("w") if weight else None
    op = torch.ops.aten._fused_rms_norm.default if fused else torch.ops.aten.rms_norm.default
    norm = graph.call_function(op, (x, normalized, w, eps))
    outputs = tuple(graph.call_function(operator.getitem, (norm, i)) for i in results) if fused else (norm,)
    graph.output(outputs)
    return torch.fx.GraphModule({}, graph)


@pytest.mark.parametrize("fused", [False, True])
def test_rms_norm_linalg(fused):
    x, w = torch.ones(7, 129, dtype=torch.bfloat16), torch.ones(129, dtype=torch.bfloat16)
    gm = rms_graph([129], fused=fused, eps=1e-6, results=(0, 1))
    text, shapes = import_fx(gm, [x, w], strided=True)
    assert shapes == ([[7, 129], [7, 1]] if fused else [[7, 129]])
    assert text.count("arith.truncf") == 1 and "math.powf" not in text
    prog = linalg.read_linalg(text)
    square, fill, total, inverse, output = prog.stmts
    assert [item[1] for item in square.body] == ["arith.extf", "arith.mulf"]
    assert prog.float_constants[fill.ins[0].scalar_ssa] == ("f32", 0.0)
    assert total.iters == ["parallel", "reduction"] and total.out.dims == [0, ("c", 0)]
    assert total.body[0][1] == "arith.addf"
    assert [item[1] for item in inverse.body][-1] == "math.rsqrt"
    assert inverse.out.array.dtype == "f32" and inverse.out.array.is_arg == fused
    assert [op.dims for op in output.ins] == [[0, 1], [0, ("c", 0)], [1]]
    assert output.out.array.dtype == "bf16" and output.out.array.is_arg


def test_rms_norm_suffix_and_rejection():
    x = torch.ones(2, 3, 5)
    text, shapes = import_fx(rms_graph([3, 5], weight=False, results=(1,)), [x])
    assert shapes == [[2, 1, 1]]
    assert linalg.read_linalg(text).stmts[2].iters == ["parallel", "reduction", "reduction"]
    with pytest.raises(UnsupportedOp, match="normalized suffix"):
        import_fx(rms_graph([3], weight=False), [x])
    with pytest.raises(UnsupportedOp, match="weight"):
        import_fx(rms_graph([5]), [x, torch.ones(3)])


def test_direct_uses_linalg_not_input_order_or_fx(monkeypatch):
    monkeypatch.setenv("AIC_COMPILE_MODE", "auto")
    args = (torch.ones(16, 24), torch.ones(8, 16))
    graph = make_fx(lambda b, a: a @ b)(*args)
    text, _ = import_fx(graph, args, strided=True)
    prog = linalg.read_linalg(text)
    # Direct uses the argument positions even when the names suggest a different order.
    rename = dict(zip(prog.argument_indices(), ("%rhs", "%lhs", "%out"), strict=True))
    prog.func_args = [(rename[name], ty) for name, ty in prog.func_args]
    for arr in prog.arrays:
        if arr.is_arg:
            arr.ssa = rename[arr.ssa]
    # There is no FX graph in the matcher. Changing the Linalg seed alone must disqualify Direct.
    with patch.object(matmul_direct, "_matmul", return_value="accepted") as emit:
        assert direct.compile_direct(prog, args) == "accepted"
        problem, _, order, _ = emit.call_args.args
        assert (problem.m, problem.n, problem.k) == (8, 24, 16)
        assert order == (1, 0)
        changed = linalg.read_linalg(text.replace("arith.constant 0.0", "arith.constant 1.0"))
        assert direct.compile_direct(changed, args) is None
        assert direct.compile_direct(prog, args[::-1]) is None
        emit.assert_called_once()


def test_match_complete_linalg_graph():
    args = (torch.ones(24), torch.ones(8, 16), torch.ones(16, 24))

    def match(fn):
        source, _ = import_fx(make_fx(fn)(*args), args, strided=True)
        return match_standalone_matmul(linalg.read_linalg(source), 3)

    for fn in (lambda z, a, b: (a @ b + z).relu(), lambda z, a, b: (z + a @ b).relu(),
               lambda z, a, b: torch.addmm(z, a, b).relu()):
        assert match(fn)[2] == (1, 2, 0)
    assert match(lambda z, a, b: (a @ b - z).relu())[2] == (1, 2, 0)
    assert match(lambda z, a, b: (a @ b + z).abs())[2] == (1, 2, 0)
    assert match(lambda z, a, b: ((a @ b + z).relu(), z)) is None
    with pytest.raises(UnsupportedOp, match="beta"):
        match(lambda z, a, b: torch.addmm(z, a, b, beta=2).relu())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("weighted,results", [(True, (0, 1)), (False, (1,)), (False, (0,))])
def test_rms_norm_cuda(monkeypatch, dtype, weighted, results):
    monkeypatch.setattr(backend, "_TARGET", "cuda")
    monkeypatch.setenv("AIC_COMPILE_MODE", "auto")
    x = torch.linspace(-2, 2, 7 * 129, device="cuda").reshape(7, 129).to(dtype)
    w = torch.linspace(0.5, 1.5, 129, device="cuda").to(dtype) if weighted else None
    args = [x, w] if weighted else [x]
    graph = rms_graph([129], weight=weighted, results=results)
    with patch.object(linalg, "read_linalg", wraps=linalg.read_linalg) as read, \
            patch.object(direct, "compile_direct", wraps=direct.compile_direct) as select, \
            patch.object(poly, "build_gpu_module", wraps=poly.build_gpu_module) as build:
        run = backend._compile(graph, args)
    read.assert_called_once()
    select.assert_called_once()
    build.assert_called_once()
    assert isinstance(select.call_args.args[0], Program)
    assert select.call_args.args[0] is build.call_args.args[0]
    assert run is not None
    expected = torch.ops.aten._fused_rms_norm.default(x, [129], w, None)
    for actual, i in zip(run(*args), results, strict=True):
        torch.testing.assert_close(actual, expected[i], check_stride=True)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
                    reason="requires SM100")
def test_matmul_route_and_nonzero_init(monkeypatch):
    monkeypatch.setattr(backend, "_TARGET", "cuda")
    monkeypatch.setenv("AIC_COMPILE_MODE", "direct")
    monkeypatch.setenv("AIC_TF32", "1")
    monkeypatch.setenv("AIC_SMEM", "1")
    x = torch.ones(1024, 1024, device="cuda")
    y = torch.zeros_like(x)
    args = (x, y)
    graph = make_fx(torch.mm)(*args)
    text, shapes = import_fx(graph, args, strided=True)
    with patch.object(linalg, "read_linalg", wraps=linalg.read_linalg) as read, \
            patch.object(poly, "build_gpu_module", side_effect=AssertionError("unexpected Poly mapping")):
        run = backend._compile(graph, args)
    read.assert_called_once()
    assert run is not None
    torch.testing.assert_close(run(*args)[0], y, atol=0, rtol=0)
    changed = text.replace("arith.constant 0.0", "arith.constant 1.0")
    with patch.object(backend, "import_fx", return_value=(changed, shapes)), \
            patch.object(poly, "build_gpu_module", wraps=poly.build_gpu_module) as build:
        run = backend._compile(graph, args)
    build.assert_called_once()
    assert run is not None
    torch.testing.assert_close(run(*args)[0], x, atol=0, rtol=0)


def test_direct_tail_leaves_fallback_intact():
    args = (torch.ones(8, 16), torch.ones(16, 24), torch.ones(24), torch.ones(8, 1))
    graph = make_fx(lambda a, b, z, s: ((a @ b + z).relu() - z) * s)(*args)
    source, _ = import_fx(graph, args, strided=True)
    prog = linalg.read_linalg(source)
    before = repr(prog)
    _, _, order, tail = match_standalone_matmul(prog, len(args))
    assert order == (0, 1, 3, 2)
    assert [op for _, op, *_ in tail.body] == ["arith.addf", "arith.maximumf", "arith.subf", "arith.mulf"]
    assert repr(prog) == before
    prog.stmts[-1].ins[1].dims = [1, ("c", 0)]
    assert match_standalone_matmul(prog, len(args)) is None
