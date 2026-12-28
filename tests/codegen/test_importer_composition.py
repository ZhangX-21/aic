"""Check FX-independent formulas, original Region boundaries and decode selection."""
import ast
from importlib.util import find_spec
from pathlib import Path

import pytest
import torch
from mlir import ir
from torch.fx.experimental.proxy_tensor import make_fx

import aic.importer
from aic.targets.nvgpu.common.attention import match_attention
from aic.targets.nvgpu.program import GpuProgram
from aic.targets.nvgpu.linalg import read_linalg
from aic.importer.common import ImporterEmitter
from aic.importer.driver import ImportTrace, import_fx
from aic.importer.matmul import addmm
from aic.importer.norm import rms_norm
from aic.importer.reduce import softmax
from aic.importer.unary import gelu
from aic.core.errors import PolyUnsupported


def test_fx_adapters_do_not_emit_arithmetic():
    for path in Path(aic.importer.__file__).parent.glob("*.py"):
        for fn in ast.parse(path.read_text()).body:
            if not isinstance(fn, ast.FunctionDef) or not any(arg.arg == "node" for arg in fn.args.args):
                continue
            for call in ast.walk(fn):
                if isinstance(call, ast.Call):
                    assert not ast.unparse(call.func).startswith(
                        ("arith.", "math.", "linalg.", "tensor.", "em.elementwise")
                    ), (path, fn.name, call.lineno)


def test_compose_without_fx():
    em = ImporterEmitter()

    def operand(shape, dtype=torch.float32):
        return em.empty(shape, dtype), shape

    x = addmm(em, operand([4]), operand([2, 3]), operand([3, 4]))
    y, rstd = rms_norm(em, gelu(em, x), [1], None, 1e-5)
    assert softmax(em, y, -1)[1] == [2, 4] and rstd[1] == [2, 1]
    q = operand([1, 2, 16], torch.bfloat16)
    assert em.dtype_of(gelu(em, q)[0]) == torch.bfloat16
    with ir.Context():
        assert ir.Module.parse(em.module("main", [])).operation.verify()


def decode(q, kv, transposed):
    lhs, rhs = (kv, q) if transposed else (q, kv)
    prob = (torch.bmm(lhs, rhs.transpose(1, 2)) * 0.123456789).softmax(1 if transposed else -1)
    return torch.bmm(prob.transpose(1, 2) if transposed else prob, kv[..., :512])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("transposed", [True, False])
@pytest.mark.parametrize("regions", [True, False])
def test_decode_boundaries(dtype, transposed, regions):
    if regions and find_spec("_aic_compute") is None:
        pytest.skip("requires AIC dialect")

    def fn(q, kv):
        return decode(q, kv, transposed)

    args = [torch.zeros(1, n, 576, dtype=dtype) for n in (2, 4)]
    trace = ImportTrace()
    text, shapes = import_fx(make_fx(fn)(*args), args, trace=trace, compute_regions=regions)
    assert list(shapes[0]) == [1, 2, 512]
    count = 6 + int(transposed)
    assert text.count('"aic.compute"') == (count if regions else 0)
    assert 'op_kind = "attention"' not in text
    for evidence in (trace, None):
        prog = read_linalg(text, fuse_special=True, trace=evidence)
        assert match_attention(prog).form == ("transposed" if transposed else "textbook")
        bad = text.replace("arith.divf", "arith.addf", 1)
        assert bad != text
        with pytest.raises(PolyUnsupported):
            match_attention(read_linalg(bad, fuse_special=True, trace=evidence))


@pytest.mark.skipif(not torch.cuda.is_available() or find_spec("_aic_compute") is None, reason="requires GPU and AIC dialect")
@pytest.mark.parametrize("transposed", [True, False])
def test_fx_decode_kernel(transposed):
    from aic.targets.nvgpu.attention.program import AttnProgram

    gen = torch.Generator(device="cuda").manual_seed(71)
    args = [torch.randn(2, n, 576, dtype=torch.bfloat16, device="cuda", generator=gen) for n in (16, 64)]
    graph = make_fx(lambda q, kv: decode(q, kv, transposed))(*args)
    text, shapes = import_fx(graph, args, strided=True, compute_regions=True)
    program = GpuProgram(text, shapes)
    assert isinstance(program.specialized, AttnProgram)
    with pytest.raises(ValueError, match="allocate their own outputs"):
        program(*args, out=[])
    actual, = program(*args)
    expected = decode(*(x.float() for x in args), transposed)
    assert actual.dtype == args[0].dtype
    assert (actual.float() - expected).abs().max() < 0.02 * expected.abs().max()


@pytest.mark.parametrize("axis,start", [(1, 0), (-1, 8)])
def test_decode_candidate_does_not_prove_axes(axis, start):
    def fn(q, kv):
        prob = (torch.bmm(q, kv.transpose(1, 2)) * 0.125).softmax(axis)
        return torch.bmm(prob, kv[..., start:start + 512])

    args = [torch.zeros(1, n, 576, dtype=torch.bfloat16) for n in (2, 4)]
    graph = make_fx(fn)(*args)
    assert aic.importer.match_attention(graph)
    trace = ImportTrace()
    text, _ = import_fx(graph, args, trace=trace)
    with pytest.raises(PolyUnsupported):
        match_attention(read_linalg(text, trace=trace))


@pytest.mark.parametrize("transposed", [True, False])
def test_decode_requires_shared_kv(transposed):
    def unshared(q, kv):
        lhs, rhs = (kv, q) if transposed else (q, kv)
        prob = (torch.bmm(lhs, rhs.transpose(1, 2)) * 0.125).softmax(1 if transposed else -1)
        return torch.bmm(prob.transpose(1, 2) if transposed else prob, q[..., :512])

    q, kv = torch.zeros(2, 1, 4, 576, dtype=torch.bfloat16)
    assert aic.importer.match_attention(make_fx(unshared)(q, kv)) is None


def test_no_aic_attention_schema():
    assert not hasattr(torch.ops.aic, "attention")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("transposed", [True, False])
def test_attention_partition_with_foreign_consumer(transposed):
    from aic.backend import _compile_partitions

    args = [torch.randn(2, n, 576, dtype=torch.bfloat16, device="cuda") for n in (16, 64)]
    graph = make_fx(lambda q, kv: torch.sin(decode(q, kv, transposed)))(*args)
    mixed = _compile_partitions(graph)
    assert mixed is not None
    calls = [n for n in mixed.graph.nodes if n.op == "call_function"]
    assert [n.target for n in calls] == [torch.ops.aten.sin.default]
    assert sum(n.op == "call_module" for n in mixed.graph.nodes) == 1
    reference = torch.sin(decode(*(x.float() for x in args), transposed))
    actual = mixed(*args)
    assert actual.dtype == args[0].dtype
    assert (actual.float() - reference).abs().max() < 0.02 * reference.abs().max()
