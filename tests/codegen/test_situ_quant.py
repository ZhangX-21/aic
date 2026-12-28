"""Check complete groups and direct launch contracts."""

import pytest
import torch

from aic.core.codegen.nvgpu.sm100.mlp.situ_quant import lower_situ_quant
from aic.problems.mlp.situ_quant import SituQuantProblem
from aic.module.mlp.situ_quant import SituQuant
from aic.core.errors import PolyUnsupported


@pytest.mark.parametrize("rows", range(1, 9))
def test_complete_groups(rows):
    plan = lower_situ_quant(SituQuantProblem(rows))
    assert plan.block[0] % 32 == 0
    assert plan.grid[0] * plan.block[0] == rows * 3584


@pytest.mark.parametrize("problem", [
    SituQuantProblem(0), SituQuantProblem(9), SituQuantProblem(True),
    SituQuantProblem(1, 4096), SituQuantProblem(1, return_activation=1),
])
def test_rejected_shape(problem):
    with pytest.raises(PolyUnsupported):
        lower_situ_quant(problem)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0), reason="needs SM100")
def test_bindings():
    op = SituQuant(1, return_activation=True)
    x = torch.zeros(7169, device="cuda", dtype=torch.bfloat16)[1:].view(1, 7168)
    for bad in (x.float(), x.cpu(), torch._neg_view(x), x[:, :-1], x.expand(2, -1)):
        with pytest.raises(ValueError):
            op(bad)
    codes, scales, activation = op(x)
    assert not codes.view(torch.uint8).any()
    assert not activation.any()
    assert (scales == 85).all()
    x.fill_(1)
    assert op(x)[2].all()
    # BF16 fixtures from SGLang for a subnormal sigmoid and a rounding boundary.
    x[0, 0], x[0, 3584] = -87.5, -29.5
    x[0, 1], x[0, 3585] = -27.875, 15.25
    expected = x.new_tensor([8.2872e-37, -4.2746e-11])
    assert torch.equal(op(x)[2][0, :2], expected)


@pytest.mark.parametrize("rows", [1, 8])
@pytest.mark.parametrize("aux", [False, True])
@pytest.mark.parametrize("regions", [False, True])
def test_situ_contract(rows, aux, regions):
    from aic.targets.nvgpu.linalg import read_linalg
    from aic.targets.nvgpu.common.contracts import match_situ
    from aic.importer.mlp.situ_quant import import_situ

    p = SituQuantProblem(rows, return_activation=aux)
    prog = read_linalg(import_situ(p, regions=regions))
    assert match_situ(prog, p) == p
    with pytest.raises(PolyUnsupported):
        match_situ(prog, SituQuantProblem(rows, return_activation=not aux))
    prog.func_args[1], prog.func_args[2] = prog.func_args[2], prog.func_args[1]
    with pytest.raises(PolyUnsupported):
        match_situ(prog, p)


@pytest.mark.parametrize("change", ["gate", "rounding", "scale", "consumer", "capture", "constant"])
def test_reject_modified_situ(change):
    from aic.targets.nvgpu.linalg import read_linalg
    from aic.targets.nvgpu.common.contracts import match_situ
    from aic.importer.mlp.situ_quant import import_situ

    p = SituQuantProblem(6)
    prog = read_linalg(import_situ(p, regions=True))
    act, _, _, peak, _, codes, sf = prog.stmts
    if change == "gate":
        act.ins[1].dims[1] = ("c", 0)
    elif change == "rounding":
        act.body.pop()
    elif change == "scale":
        sf.ins[0].array = peak.out.array
    elif change == "consumer":
        prog.stmts.append(act)
    elif change == "capture":
        codes.captures = ()
    else:
        key = next(k for k, (_, value) in prog.float_constants.items() if value == 25.)
        prog.float_constants[key] = ("f32", 24.)
    with pytest.raises(PolyUnsupported):
        match_situ(prog, p)


@pytest.mark.parametrize("regions", [False, True])
@pytest.mark.parametrize("fast", [False, True])
def test_situ_checks_exp_flags_independently_of_metadata(regions, fast):
    import re

    from aic.targets.nvgpu.linalg import read_linalg
    from aic.targets.nvgpu.common.contracts import match_situ
    from aic.importer.mlp.situ_quant import import_situ

    p = SituQuantProblem(6)
    source = import_situ(p, regions=regions)
    flags = "fastmath<fast> " if fast else ""
    source, count = re.subn(r"(math\.exp2 %\w+) : f32", r"\1 " + flags +
                            "{test.other = #arith.fastmath<none>} : f32", source, count=1)
    assert count == 1
    prog = read_linalg(source)
    if fast:
        with pytest.raises(PolyUnsupported):
            match_situ(prog, p)
    else:
        assert match_situ(prog, p) == p


@pytest.mark.parametrize("regions", [False, True])
def test_fast_activation_requires_exact_flags(regions):
    from aic.targets.nvgpu.linalg import read_linalg
    from aic.targets.nvgpu.common.contracts import match_situ
    from aic.importer.mlp.situ_quant import import_situ

    regular = SituQuantProblem(1)
    fast = SituQuantProblem(1, fast_activation=True)
    src = import_situ(fast, regions=regions)
    assert match_situ(read_linalg(src), fast) == fast
    with pytest.raises(PolyUnsupported):
        match_situ(read_linalg(src), regular)
    with pytest.raises(PolyUnsupported):
        match_situ(read_linalg(import_situ(regular, regions=regions)), fast)
    for flag in ("afn", "arcp"):
        for replacement in ("", "fastmath<fast>"):
            changed = src.replace(f"fastmath<{flag}>", replacement, 1)
            assert changed != src
            with pytest.raises(PolyUnsupported):
                match_situ(read_linalg(changed), fast)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0), reason="needs SM100")
def test_fast_activation_signed_zero():
    # ERNIE fast SiTU values whose last FP32 product is subnormal.
    x = torch.zeros((1, 7168), device="cuda", dtype=torch.bfloat16)
    x[0, :3] = x.new_tensor([-87., -87., -86.5])
    x[0, 3584:3587] = x.new_tensor([0.1474609375, -0.10693359375, 0.07080078125])
    op = SituQuant(1, return_activation=True, fast_activation=True)
    expected = x.new_tensor([-0., 0., -0.])
    assert torch.equal(op(x)[2][0, :3].view(torch.int16), expected.view(torch.int16))
