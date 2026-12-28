"""End-to-end ABI and provenance regressions for mutable programs."""
import numpy as np
import pytest
import torch
import tests.ops.framework  # noqa: F401
from torch.fx.experimental.proxy_tensor import make_fx

from aic.backend import _compile
from aic.targets.nvgpu.common.attention import match_attention
from aic.targets.nvgpu.program import GpuProgram
from aic.targets.nvgpu.linalg import read_linalg
from aic.fusion.attention import AttentionContext, match_attention as candidate
from aic.fusion.driver import discover, select
from aic.targets.nvgpu.common.softmax import fuse_softmax
from aic.fusion.registry import Priority, registry
from aic.importer import import_fx
from aic.importer.driver import ImportTrace
from aic.targets.cpu.program import compile_kernel
from aic.core.errors import PolyUnsupported


@pytest.mark.parametrize("schedule", ["base", "poly"])
def test_cpu_destinations(schedule):
    x = torch.tensor([-1., 2., 3., -4.], dtype=torch.float16)
    args = [x, x.float()]
    gm = make_fx(lambda a, b: (a.relu(), b.relu()))(*args)
    text, shapes = import_fx(gm, args)
    kernel = compile_kernel(text, shapes, schedule=schedule)
    actual = kernel(*(a.numpy() for a in args))
    for out, expected in zip(actual, gm(*args), strict=True):
        np.testing.assert_array_equal(out, expected.numpy(), strict=True)
    with pytest.raises(ValueError):
        kernel(x.float().numpy(), x.float().numpy())
    with pytest.raises(ValueError):
        compile_kernel(text, shapes, out_dtypes=["float32"] * 2)


def test_cpu_original_fallback():
    from aic import aic_backend
    for dtype in (torch.float16, torch.bfloat16):
        x = torch.tensor([-1., 2., 3., -4.], dtype=dtype)
        gm = make_fx(torch.relu)(x)
        assert (_compile(gm, [x]) is None) == (dtype == torch.bfloat16)
        out = torch.compile(torch.relu, backend=aic_backend, fullgraph=True)(x)
        assert out.dtype == dtype and torch.equal(out, x.relu())


def softmax():
    x = torch.zeros(2, 32)
    trace = ImportTrace()
    text, shapes = import_fx(make_fx(lambda v: v.softmax(-1))(x), [x], trace=trace)
    return text, shapes, trace


@pytest.mark.parametrize("change", ["none", "rename", "body", "text", "consumer", "axis", "alias"])
def test_softmax_source(change):
    text, _, trace = softmax()
    if change == "text":
        text = text.replace("arith.divf", "arith.addf")
    prog = read_linalg(text, trace=trace)
    div = next(s for s in prog.stmts if getattr(s, "tag", "").startswith("softmax:div"))
    if change == "body":
        name, _, args, attrs = div.body[-1]
        div.body[-1] = name, "arith.addf", args, attrs
    elif change == "rename":
        _, op, args, attrs = div.body[-1]
        div.body[-1] = "%fresh", op, args, attrs
        div.yield_name = "%fresh"
    elif change == "consumer":
        prog.copies.append((div.ins[0].array, div.out.array.ssa))
    elif change == "axis":
        div.ins[1].dims = [1]
    elif change == "alias":
        div.ins[0].array.alias_of = div.out.array
    fuse_softmax(prog)
    assert any(getattr(s, "softmax", False) for s in prog.stmts) == (change in ("none", "rename"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_same_tag_different_arithmetic():
    text, shapes, _ = softmax()
    x = torch.zeros(2, 32, device="cuda")
    for code, expected in ((text, 1 / 32), (text.replace("arith.divf", "arith.addf"), 33.)):
        assert torch.equal(GpuProgram(code, shapes)(x)[0], torch.full_like(x, expected))


@pytest.mark.parametrize("transpose", [False, True])
def test_attention_reordered_inputs(transpose):
    def decode(kv, q):
        if transpose:
            prob = (torch.bmm(kv, q.transpose(1, 2)) * .125).softmax(1).transpose(1, 2)
        else:
            prob = (torch.bmm(q, kv.transpose(1, 2)) * .125).softmax(-1)
        return torch.bmm(prob, kv[..., :512])

    args = [torch.zeros(2, n, 576, dtype=torch.bfloat16) for n in (64, 16)]
    gm = make_fx(decode)(*args)
    ctx = AttentionContext(gm)
    choice, = select(ctx, discover(ctx, registry))
    assert choice.priority == Priority.SPECIAL and choice.kind == "mla_decode_fx"
    text, _ = import_fx(gm, args)
    problem = match_attention(read_linalg(text))
    assert (problem.q, problem.kv) == (1, 0)
    output = next(n for n in gm.graph.nodes if n.op == "output")
    scores = next(n for n in gm.graph.nodes if n.target == torch.ops.aten.bmm.default)
    output.args = ((output.args[0], scores),)
    assert candidate(gm) is None
    with pytest.raises(PolyUnsupported):
        match_attention(read_linalg(text.replace("arith.divf", "arith.addf")))


def test_rebind_mix_after_input_permutation():
    from aic.targets.nvgpu.common.operators import match_mhc_post

    args = (torch.zeros(2, 4, 4), torch.zeros(2, 4, 16, dtype=torch.bfloat16),
            torch.zeros(2, 4, 1), torch.zeros(2, 16, dtype=torch.bfloat16))
    graph = make_fx(lambda c, r, p, x: torch.ops.fixture_fx.mhc_post(x, r, p, c))(*args)
    text, _ = import_fx(graph, args, compute_regions=True)
    p = read_linalg(text)
    assert [a.ssa for a in match_mhc_post(p)] == ["%a3", "%a1", "%a2", "%a0", "%a4"]


def test_fresh_call_requires_no_replay(monkeypatch):
    from aic.targets.nvgpu.common import operators
    from aic.core.semantics import current_selection

    args = (torch.zeros(2, 16, dtype=torch.bfloat16), torch.zeros(2, 4, 16, dtype=torch.bfloat16),
            torch.zeros(2, 4, 1), torch.zeros(2, 4, 4))
    graph = make_fx(torch.ops.fixture_fx.mhc_post.default)(*args)
    trace = ImportTrace()
    text, _ = import_fx(graph, args, compute_regions=True, trace=trace)
    p = read_linalg(text, trace=trace)
    with monkeypatch.context() as m:
        m.setattr(operators, "call_source", lambda *args: pytest.fail("unexpected replay"))
        assert operators.match_mhc_post(p)
    st, = p.stmts
    st.body[-2][2][-1] = st.in_args[1]
    assert not current_selection(p)
    with pytest.raises(PolyUnsupported):
        operators.match_mhc_post(p)


def test_forged_low_level_softmax():
    text, _, _ = softmax()
    p = read_linalg(text)
    p.stmts[-1].softmax = True
    with pytest.raises(PolyUnsupported):
        fuse_softmax(p)


def test_independent_ssa_order():
    from aic.targets.nvgpu.common.operators import match_mhc_post

    args = (torch.zeros(2, 16, dtype=torch.bfloat16), torch.zeros(2, 4, 16, dtype=torch.bfloat16),
            torch.ones(2, 4, 1), torch.zeros(2, 4, 4))
    p = read_linalg(import_fx(make_fx(torch.ops.fixture_fx.mhc_post.default)(*args), args)[0])
    st, = p.stmts
    # Two independent BF16 extensions may be hoisted without changing FMA order.
    ext = [i for i, (_, op, _, _) in enumerate(st.body) if op == "arith.extf"]
    st.body.insert(ext[0], st.body.pop(ext[1]))
    assert match_mhc_post(p)


def test_cpu_cast_uses_destination_type():
    x = torch.tensor([-1., .5, 2.], dtype=torch.float16)
    gm = make_fx(lambda a: (a.float(), a.relu()))(x)
    run = _compile(gm, [x])
    assert run is not None
    first, second = run(x)
    assert first.dtype == torch.float32 and torch.equal(first, x.float())
    assert second.dtype == torch.float16 and torch.equal(second, x.relu())


@pytest.mark.parametrize("tag", ["softmax:max:0", "softmax:invalid", "softmax:div:x"])
def test_softmax_incomplete_or_duplicate_role(tag):
    text, _, _ = softmax()
    p = read_linalg(text)
    p.stmts[-1].tag = tag
    fuse_softmax(p)
    assert not any(getattr(s, "softmax", False) for s in p.stmts)


def test_copy_destinations_follow_function_arguments():
    from aic.core.semantics import current_selection, remember_selection, verify_import

    x = torch.ones(4, 8)
    text, _ = import_fx(make_fx(lambda a: (a, a.relu()))(x), (x,))
    prog = read_linalg(text)
    src, dst = prog.copies[0]
    assert prog.argument_indices()[dst] == 1
    verify_import(prog, text)
    remember_selection(prog, imported=True)
    assert current_selection(prog, imported=True)

    # Both output shapes match. Redirecting the copy still changes the graph.
    prog.copies[0] = src, prog.func_args[2][0]
    assert not current_selection(prog, imported=True)
    with pytest.raises(PolyUnsupported):
        verify_import(prog, text)
