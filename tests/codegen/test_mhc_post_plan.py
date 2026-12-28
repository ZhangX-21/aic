from types import SimpleNamespace

import pytest

from aic.core.codegen.nvgpu.sm100.mhc.post import lower_mhc_post
from aic.problems.mhc.post import MhcPostProblem
from aic.core.errors import PolyUnsupported
from aic.sched.nvgpu.sm100.mhc.post import MhcPostSchedule, mhc_post_schedule


def plan(n, h, threads):
    row = SimpleNamespace(shape=(n, h), strides=None, align=16)
    res = SimpleNamespace(shape=(n, 4, h), strides=None, align=16)
    return lower_mhc_post(MhcPostProblem(n, 4, h), MhcPostSchedule(threads), [row, res, None, None, res])


@pytest.mark.parametrize("h,blocks,tail", [(8, 1, True), (1024, 1, False), (1032, 2, True), (4096, 4, False)])
def test_tail(h, blocks, tail):
    result = plan(65535, h, 128)
    assert result.grid == (blocks, 65535, 1)
    assert result.has_tail is tail


@pytest.mark.parametrize("n,h,threads", [(65536, 8, 32), (1, 513, 128), (1, 1024, 0), (1, 1024, 1025)])
def test_reject(n, h, threads):
    with pytest.raises(PolyUnsupported):
        plan(n, h, threads)


def test_override(monkeypatch):
    monkeypatch.setenv("AIC_MHC_THREADS", "96")
    assert mhc_post_schedule(MhcPostProblem(1, 4, 1024)).threads == 96


def test_fusion_guards():
    import torch
    from mlir import ir
    from torch.fx.experimental.proxy_tensor import make_fx

    from aic.targets.nvgpu.common.operators import match_mhc_post
    from aic.importer import import_fx
    from aic.core.linalg import extract

    args = (torch.zeros(2, 16, dtype=torch.bfloat16), torch.zeros(2, 4, 16, dtype=torch.bfloat16),
            torch.ones(2, 4, 1), torch.zeros(2, 4, 4))
    graph = make_fx(lambda *xs: torch.ops.fixture_fx.mhc_post(*xs))(*args)
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(import_fx(graph, args)[0])
        assert module.operation.verify()
        prog = extract(module)
    st, = prog.stmts
    assert match_mhc_post(prog)[1] is st.ins[2].array
    for obj, field, bad in ((st, "yield_name", st.in_args[0]), (st.ins[0], "dims", [0, 1]),
                            (st.ins[1], "off", [0, 0, 1]), (st.out, "dims", [1, 0, 2])):
        original = getattr(obj, field)
        setattr(obj, field, bad)
        with pytest.raises(PolyUnsupported):
            match_mhc_post(prog)
        setattr(obj, field, original)


def test_placeholder_must_be_consumed():
    from aic.targets.nvgpu.common.operators import match_mhc_post

    other = SimpleNamespace(tag=None)
    post = SimpleNamespace(tag="mhcpost:0")
    assert match_mhc_post(SimpleNamespace(stmts=[other, other])) is None
    for stmts in ([other, post], [post, other], [post, post], [SimpleNamespace(tag="mhcpost:1")]):
        with pytest.raises(PolyUnsupported):
            match_mhc_post(SimpleNamespace(stmts=stmts))


@pytest.mark.parametrize("streams", [1, 4, 8])
def test_mhc_post_chain(streams):
    import torch
    from torch.fx.experimental.proxy_tensor import make_fx

    from aic.targets.nvgpu.linalg import read_linalg
    from aic.targets.nvgpu.common.operators import match_mhc_post
    from aic.importer import import_fx

    args = (torch.zeros(2, 16, dtype=torch.bfloat16), torch.zeros(2, streams, 16, dtype=torch.bfloat16),
            torch.ones(2, streams, 1), torch.zeros(2, streams, streams))
    graph = make_fx(torch.ops.fixture_fx.mhc_post.default)(*args)
    text, _ = import_fx(graph, args, compute_regions=True)
    prog = read_linalg(text, fuse_special=True)
    assert [group.kind for group in prog.groups] == ["mhc_post"]
    assert match_mhc_post(prog)[1].shape == [2, streams, 16]
    st, = prog.stmts
    assert sum(op == "math.fma" for _, op, _, _ in st.body) == streams
    # Feed the final FMA an unrelated accumulator, retaining the anchor tag.
    st.body[-2][2][-1] = st.in_args[1]
    with pytest.raises(PolyUnsupported):
        match_mhc_post(prog)


def test_integer_launch_geometry():
    with pytest.raises(PolyUnsupported):
        plan(3, 4096, 1.5)
