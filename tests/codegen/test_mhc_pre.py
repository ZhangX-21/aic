from types import SimpleNamespace

import pytest

from aic.core.codegen.nvgpu.sm100.mhc.pre import lower_mhc_pre
from aic.problems.mhc.pre import MhcPreProblem
from aic.core.errors import PolyUnsupported
from aic.sched.nvgpu.sm100.mhc.pre import MhcPreSchedule, mhc_pre_schedule


def plan(n, h, schedule=None, alignment=16):
    def tensor(*shape):
        return SimpleNamespace(shape=shape, strides=None, align=alignment)

    problem = MhcPreProblem(n, h, 4, 1e-6, 1e-6, 1e-6, 2.0, 20, 1e-6, 1)
    arrays = [None] * 4 + [tensor(n, 4, h), tensor(h), None, None, tensor(n, h)]
    return lower_mhc_pre(problem, schedule or mhc_pre_schedule(problem), arrays)


@pytest.mark.parametrize("n,h", [(1, 256), (7, 512), (33, 768), (512, 1024), (8192, 4096)])
def test_coverage(n, h):
    result = plan(n, h)
    assert result.chunks * result.block[0] * 8 == h
    assert result.warps * 32 == result.block[0]
    tile = 1
    assert (result.grid[0] - 1) * tile < n <= result.grid[0] * tile


def test_rejections():
    with pytest.raises(PolyUnsupported):
        plan(1, 4096, alignment=8)
    with pytest.raises(PolyUnsupported):
        plan(1, 4096, MhcPreSchedule(96, 2))
    with pytest.raises(PolyUnsupported):
        plan(1, 1032)


def test_measured_preload():
    assert plan(256, 1024).schedule.unroll_splits
    assert plan(1024, 1024).schedule.unroll_splits
    assert not plan(256, 4096).schedule.unroll_splits
    assert plan(256, 4096).schedule.early_rows == 4
    assert plan(256, 4096).warps == 8
    assert plan(1024, 4096).schedule.early_rows == 2


@pytest.mark.parametrize("regions", [False, True])
@pytest.mark.parametrize("fleet,repeat", [(True, 20), (False, 1)])
def test_fusion_guards(regions, fleet, repeat):
    import torch
    from torch.fx.experimental.proxy_tensor import make_fx

    from aic.targets.nvgpu.linalg import read_linalg
    from aic.targets.nvgpu.common.operators import match_mhc_pre
    from aic.importer import import_fx

    def pre(*args):
        return torch.ops.fixture_fx.mhc_pre_big_fuse(*args, 1e-6, 2e-6, 3e-6, 2., repeat, 4e-6, fleet)

    args = (torch.zeros(4, 2, 32), torch.zeros(4, 2), torch.ones(3), torch.zeros(24),
            torch.zeros(2, 4, 513, dtype=torch.bfloat16), torch.ones(513, dtype=torch.bfloat16))
    source = import_fx(make_fx(pre)(*args), args, compute_regions=regions)[0]
    prog = read_linalg(source, fuse_special=True)
    assert [g.kind for g in prog.groups] == (["mhc_pre_big_fuse"] if regions else [])
    assert match_mhc_pre(prog)["cfg"]["repeat"] == repeat
    _, sums, _, mixes, rms, gates, post, logits, exp, row, column, *_ = prog.stmts
    comb, mix, _, square, layer = prog.stmts[-5:]
    with pytest.raises(PolyUnsupported):
        match_mhc_pre(SimpleNamespace(stmts=[post, layer]))
    tag = rms.tag
    for replacement in ("repeat=20,repeat=20", "repeat=0", "repeat=nan", "repeat=20,fleet=1"):
        rms.tag = tag.replace(f"repeat={repeat}", replacement)
        with pytest.raises(PolyUnsupported):
            match_mhc_pre(prog)
    rms.tag = tag
    for obj, field, bad in (
        (sums.ins[0], "dims", [1, 0]), (mixes, "out_read", False),
        (rms, "body", rms.body[1:]), (post, "yield_name", post.in_args[0]),
        (post.ins[0], "array", gates.ins[0].array), (logits.ins[2], "dims", [("c", 1)]),
        (exp, "body", exp.body[:-1]), (row, "body", column.body),
        (column.ins[1], "dims", row.ins[1].dims), (comb, "yield_name", comb.out_arg),
        (mix, "body", mix.body[:-1]), (square.ins[0], "array", gates.out.array),
        (layer, "yield_name", layer.in_args[0]), (layer.ins[2], "dims", [0]),
    ):
        original = getattr(obj, field)
        setattr(obj, field, bad)
        with pytest.raises(PolyUnsupported):
            match_mhc_pre(prog)
        setattr(obj, field, original)


@pytest.mark.parametrize("index,value", [
    (0, float("nan")), (4, 0), (4, 65), (4, 1.5), (4, True), (6, 1),
])
def test_pre_rejects_invalid_constants(index, value):
    from aic.importer import UnsupportedOp
    from aic.importer.mhc.mix import MHC_PRE_BIG_FUSE

    scalars = [1e-6, 2e-6, 3e-6, 2., 20, 4e-6, True]
    scalars[index] = value
    tensors = [None] * MHC_PRE_BIG_FUSE.tensors
    node = SimpleNamespace(args=tensors + scalars, kwargs={})
    with pytest.raises(UnsupportedOp):
        MHC_PRE_BIG_FUSE.fn(None, node, tensors)


def test_integer_launch_geometry():
    with pytest.raises(PolyUnsupported):
        plan(3, 4096, MhcPreSchedule(128.0, 1))
