from types import SimpleNamespace

import pytest

from aic.core.codegen.nvgpu.sm100.mhc.head import lower_hc_head
from aic.problems.mhc.head import HcHeadProblem
from aic.core.errors import PolyUnsupported
from aic.sched.nvgpu.sm100.mhc.head import HcHeadSchedule, hc_head_schedule


def plan(n, h, schedule=None, alignment=16):
    def tensor(*shape):
        return SimpleNamespace(shape=shape, strides=None, align=alignment)

    problem = HcHeadProblem(n, h, 1e-6, 1e-6)
    arrays = [tensor(n, 4, h), tensor(4, 4 * h), None, None, tensor(n, h)]
    return lower_hc_head(problem, schedule or hc_head_schedule(problem), arrays)


@pytest.mark.parametrize("n,h", [(1, 2048), (7, 4096), (8, 2048), (9, 4096), (8192, 4096)])
def test_coverage(n, h):
    result = plan(n, h)
    assert result.schedule.tokens_per_block == (1 if n <= 7 else 3)
    assert result.chunks * result.block[0] * 8 == h
    assert result.warps * 32 == result.block[0]
    tile = result.schedule.tokens_per_block
    assert (result.grid[0] - 1) * tile < n <= result.grid[0] * tile


def test_rejections():
    with pytest.raises(PolyUnsupported):
        plan(1, 4096, alignment=8)
    with pytest.raises(PolyUnsupported):
        plan(1, 4096, HcHeadSchedule(0))
    with pytest.raises(PolyUnsupported):
        plan(1, 1032)


def imported(fn, *args):
    from torch.fx.experimental.proxy_tensor import make_fx

    from aic.targets.nvgpu.linalg import read_linalg
    from aic.importer import import_fx

    source = import_fx(make_fx(fn)(*args), args)[0]
    return read_linalg(source)


def test_shared_mix_import():
    import torch

    def pre(*args):
        return torch.ops.fixture_fx.mhc_pre_big_fuse(*args, 1e-6, 1e-6, 1e-6, 2., 3, 1e-6, True)

    x = torch.zeros(2, 4, 2048, dtype=torch.bfloat16)
    pre_graph = imported(pre, torch.zeros(1, 2, 24), torch.zeros(1, 2), torch.ones(3), torch.zeros(24),
                         x, torch.ones(2048, dtype=torch.bfloat16))
    from aic.targets.nvgpu.common.operators import match_mhc_pre

    assert match_mhc_pre(pre_graph)["cfg"]["repeat"] == 3
    post_graph = imported(torch.ops.fixture_fx.mhc_post.default, x[:, 0].contiguous(), x, torch.ones(2, 4, 1),
                          torch.ones(2, 4, 4))
    assert post_graph.stmts[0].tag == "mhcpost:0"


def test_head_anchor():
    import torch

    from aic.targets.nvgpu.common.operators import match_hc_head

    def head(*args):
        return torch.ops.fixture_fx.mhc_head(*args, 1e-6, 2e-6)

    prog = imported(head, torch.zeros(2, 4, 2048, dtype=torch.bfloat16), torch.zeros(4, 8192),
                    torch.ones(1), torch.zeros(4))
    assert match_hc_head(prog)["cfg"] == dict(norm_eps=1e-6, hc_eps=2e-6)
    st = prog.stmts[-2]
    with pytest.raises(PolyUnsupported):
        match_hc_head(SimpleNamespace(stmts=[st, st]))
    tag = st.tag
    for suffix in ("norm_eps=0", "norm_eps=1,hc_eps=nan", "norm_eps=1,norm_eps=2,hc_eps=1"):
        st.tag = "hchead:" + suffix
        with pytest.raises(PolyUnsupported):
            match_hc_head(prog)
    st.tag = tag
    st.ins[0].array.view = (st.ins[0].array, [1, 0, 0])
    with pytest.raises(PolyUnsupported):
        match_hc_head(prog)
    del st.ins[0].array.view
    st.ins[0].dims[1] = ("c", 1)
    with pytest.raises(PolyUnsupported):
        match_hc_head(prog)


@pytest.mark.parametrize("regions", [False, True])
@pytest.mark.parametrize("mutation", ["fill", "square", "projection", "epsilon", "gate", "row", "result"])
def test_head_dataflow(regions, mutation):
    import torch
    from torch.fx.experimental.proxy_tensor import make_fx

    from aic.targets.nvgpu.linalg import read_linalg
    from aic.targets.nvgpu.common.operators import match_hc_head
    from aic.importer import import_fx

    args = (torch.ones(2, 4, 513, dtype=torch.bfloat16), torch.ones(4, 2052), torch.ones(1), torch.zeros(4))
    graph = make_fx(lambda *xs: torch.ops.fixture_fx.mhc_head(*xs, 1e-6, 2e-6))(*args)
    text, _ = import_fx(graph, args, compute_regions=regions)
    prog = read_linalg(text, fuse_special=True)
    assert [g.kind for g in prog.groups] == (["mhc_head"] if regions else [])
    match = match_hc_head(prog)
    # The width restriction belongs to lowering, not semantic matching.
    with pytest.raises(PolyUnsupported, match="invalid mhc_head tile"):
        lower_hc_head(HcHeadProblem(2, 513, **match["cfg"]), HcHeadSchedule(1), match["arrays"])
    init, square, _, dot, gate, mix = prog.stmts
    if mutation == "fill":
        prog.float_constants[init.ins[0].scalar_ssa] = ("f32", 1.0)
    elif mutation == "square":
        square.body[1][2][0] = square.out_arg
    elif mutation == "projection":
        dot.ins[1].dims[:2] = [2, 1]
    elif mutation == "epsilon":
        gate.body[1][2][1] = gate.body[-1][2][1]
    elif mutation == "gate":
        gate.body[4][2][1] = gate.in_args[3]
    elif mutation == "row":
        mix.ins[5].dims[1] = ("c", 0)
    else:
        mix.yield_name = mix.in_args[4]
    with pytest.raises(PolyUnsupported):
        match_hc_head(prog)


def test_integer_launch_geometry():
    with pytest.raises(PolyUnsupported):
        plan(3, 4096, HcHeadSchedule(1.5))
