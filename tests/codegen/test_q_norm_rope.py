"""Q Norm must consume the full head before rotating its final 32 pairs."""

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

import aic
from aic.core.codegen.nvgpu.generic.rope_lowering import lower_rope
from aic.targets.nvgpu.linalg import read_linalg
from aic.targets.nvgpu.common.operators import match_rope
from aic.importer import import_fx
from tests.ops.framework.rope import q_norm_rope
from aic.core.errors import PolyUnsupported


def qnr_program(tag="qnr:1e-06"):
    args = (torch.empty(9, 57, 512, dtype=torch.bfloat16), torch.empty(128, 64),
            torch.arange(9, dtype=torch.int32))
    graph = make_fx(lambda x, f, p: q_norm_rope(x, f, p, 1e-6))(*args)
    prog = read_linalg(import_fx(graph, args, strided=True)[0])
    prog.stmts[-1].tag = tag
    return prog


@pytest.mark.parametrize("index", [0, 1, 5, 6, 7])
def test_qnr_rejects_changed_dataflow(index):
    prog = qnr_program()
    prog.stmts[index].body.pop()
    with pytest.raises(PolyUnsupported):
        match_rope(prog)


@pytest.mark.parametrize("tag", ["qnr:", "qnr:nan", "qnr:-1", "qnr:1e40", "qnr:0.01", "rope:0"])
def test_invalid_qnr_tag(tag):
    with pytest.raises(PolyUnsupported):
        match_rope(qnr_program(tag))


def test_qnr_layout():
    prog = qnr_program()
    match = match_rope(prog)
    assert match.problem.norm_eps == 1e-6
    assert lower_rope(match, 8).alignment == 16
    match.source.strides = [57 * 514, 514, 1]
    with pytest.raises(PolyUnsupported):
        lower_rope(match, 8)
    prog.stmts.append(prog.stmts[0])
    with pytest.raises(PolyUnsupported):
        match_rope(prog)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "tokens,heads", [(1, 64), (7, 64), (9, 57), (256, 64), (1024, 64), (4096, 64), (8192, 64)]
)
def test_qnr_launch(tokens, heads, monkeypatch):
    monkeypatch.setenv("AIC_COMPILE_MODE", "poly")
    torch._dynamo.reset()
    torch.manual_seed(tokens)
    q = torch.randn(tokens, heads, 512, device="cuda", dtype=torch.bfloat16)
    freq = torch.randn(128, 64, device="cuda")
    pos = torch.arange(tokens, device="cuda", dtype=torch.int32) % 128
    compiled = torch.compile(
        lambda x, f, p: q_norm_rope(x, f, p, 1e-6), backend=aic.aic_backend, dynamic=False
    )
    compiled(q, freq, pos)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profiler:
        result = compiled(q, freq, pos)
        torch.cuda.synchronize()
    kernels = [e.key for e in profiler.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    assert kernels == ["aic_k0_q_norm_rope"]
    if tokens <= 9:
        expected = q_norm_rope(q, freq, pos, 1e-6)
        assert torch.equal(result.view(torch.int16), expected.view(torch.int16))


def test_prefixed_kernel_symbols():
    from mlir import ir

    from aic.core.linalg import extract
    from aic.targets.nvgpu.poly import build_gpu_module

    x = torch.randn(8, 16)
    text, _ = import_fx(make_fx(lambda a: (a + a, a * a))(x), (x,), strided=True)
    with ir.Context():
        module = ir.Module.parse(text)
        code, specs = build_gpu_module(extract(module), name_prefix="profile")
        gpu_module = ir.Module.parse(code)
        assert gpu_module.operation.verify()
        kernels = gpu_module.body.operations[0].regions[0].blocks[0].operations
        names = [op.attributes["sym_name"].value for op in kernels if "sym_name" in op.attributes]
        assert names == [spec.name for spec in specs] == ["profile_k0", "profile_k1"]


def test_single_token_schedule():
    from aic.core.dtypes import int32
    from aic.problems.rope import RopeProblem
    from aic.sched.nvgpu.common.rope import rope_warps

    assert rope_warps(RopeProblem(1, 64, int32, False, 1e-6)) == 4
    assert rope_warps(RopeProblem(1, 57, int32, False, 1e-6)) == 4
    assert rope_warps(RopeProblem(7, 64, int32, False, 1e-6)) == 4
    assert rope_warps(RopeProblem(1, 64, int32, False)) == 4


@pytest.mark.parametrize("generalized", [False, True])
@pytest.mark.parametrize("variant", ["forward", "inverse", "norm"])
@pytest.mark.parametrize("fault", [None, "direction", "rounding"])
@pytest.mark.parametrize("tokens,heads", [(2, 3), (1, 1)])
def test_independent_rotation_contract(monkeypatch, generalized, variant, fault, tokens, heads):
    from mlir import ir

    from aic.core.dialects import arith, math
    from aic.importer import rope as importer
    from tests.ops.framework.rope import rope
    from aic.core.linalg import extract

    original = importer.rotate_components

    def faulty(r, a, b, c, s, *, inverse):
        if fault == "direction":
            return original(r, a, b, c, s, inverse=not inverse)
        # Keep the opcode sequence and mathematical result. Swap which
        # product of one component rounds before the FMA.
        if inverse:
            real = math.fma(r, b, s, arith.mulf(r, a, c))
            return real, math.fma(r, b, c, arith.negf(r, arith.mulf(r, a, s)))
        real = math.fma(r, a, c, arith.negf(r, arith.mulf(r, b, s)))
        return real, math.fma(r, b, c, arith.mulf(r, a, s))

    if fault:
        monkeypatch.setattr(importer, "rotate_components", faulty)
    norm = variant == "norm"
    op, scalar = (q_norm_rope, 1e-6) if norm else (rope, variant == "inverse")
    args = (torch.empty(tokens, heads, 512 if norm else 64, dtype=torch.bfloat16),
            torch.empty(17, 64), torch.arange(tokens))
    graph = make_fx(lambda x, f, p: op(x, f, p, scalar))(*args)
    text = import_fx(graph, args, strided=True)[0]
    with ir.Context():
        prog = read_linalg(text) if generalized else extract(ir.Module.parse(text))
    assert prog.stmts[-1].tag == ("qnr:1e-06" if norm else f"rope:{int(scalar)}")
    if fault:
        with pytest.raises(PolyUnsupported):
            match_rope(prog)
    else:
        assert match_rope(prog).problem.inverse == (variant == "inverse")
