"""Exercise grouped reduction, both results, launch geometry and the physical UE8M0 layout."""

import pytest
import torch
from mlir import ir
from torch.fx.experimental.proxy_tensor import make_fx

import aic
from aic.core.codegen.nvgpu.generic.group_quant_lowering import lower_group_quant
from aic.core.dtypes import bfloat16, float8_e4m3fn, int32
from aic.problems.group_quant import GroupQuantProblem
from aic.core.codegen.nvgpu.generic.operands import GroupQuantMatch
from aic.importer import import_fx
from tests.ops.framework.quant import group_quant_ue8m0
from aic.core.linalg import Array
from aic.core.errors import PolyUnsupported
from aic.sched.nvgpu.common.group_quant import GroupQuantSchedule, group_quant_schedule


def _match():
    return GroupQuantMatch(
        GroupQuantProblem(7, 3584),
        Array("x", [7, 3584], dtype=bfloat16),
        Array("q", [7, 3584], dtype=float8_e4m3fn),
        Array("s", [7, 7], dtype=int32, is_arg=True, strides=[1, 8]),
    )


def test_group_quant_ir():
    args = (torch.randn(7, 3584, dtype=torch.bfloat16),)
    text, _ = import_fx(make_fx(group_quant_ue8m0)(*args), args, strided=True)
    with ir.Context():
        module = ir.Module.parse(text)
        assert module.operation.verify()
        ops = module.body.operations[0].regions[0].blocks[0].operations
        assert [op.attributes["aic.tag"].value for op in ops if "aic.tag" in op.attributes] == [
            "gquant:q:0",
            "gquant:s:0",
        ]


def test_group_quant_geometry(monkeypatch):
    monkeypatch.delenv("AIC_QUANT_WARPS", raising=False)
    match = _match()
    plan = lower_group_quant(match, group_quant_schedule(match.problem))
    assert plan.grid == (7, 1, 1)
    assert plan.block == (224, 1, 1)
    assert lower_group_quant(match, GroupQuantSchedule(4)).grid == (13, 1, 1)


@pytest.mark.parametrize("warps", [0, 33])
def test_invalid_launch(warps):
    with pytest.raises(PolyUnsupported):
        lower_group_quant(_match(), GroupQuantSchedule(warps))


def test_invalid_layout():
    match = _match()
    match.scales.strides = [7, 1]
    with pytest.raises(PolyUnsupported):
        lower_group_quant(match, GroupQuantSchedule(4))
    match = _match()
    match.source.align = 2
    with pytest.raises(PolyUnsupported):
        lower_group_quant(match, GroupQuantSchedule(4))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("tokens,columns", [(1, 1024), (7, 512), (33, 3584), (256, 1024)])
def test_native_quant(tokens, columns, monkeypatch):
    monkeypatch.setenv("AIC_COMPILE_MODE", "poly")
    torch._dynamo.reset()
    x = torch.randn(tokens, columns, device="cuda", dtype=torch.bfloat16)
    compiled = torch.compile(lambda x: group_quant_ue8m0(x), backend=aic.aic_backend, dynamic=False)
    compiled(x)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profiler:
        codes, scales = compiled(x)
        torch.cuda.synchronize()
    kernels = [e.key for e in profiler.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    assert kernels == ["aic_k0_group_quant_ue8m0"]
    ref, packed = group_quant_ue8m0(x)
    assert torch.equal(codes.view(torch.uint8), ref.view(torch.uint8))
    assert torch.equal(scales, packed)
    assert scales.stride() == packed.stride()


def _program():
    from aic.targets.nvgpu.linalg import read_linalg

    args = (torch.randn(7, 3584, dtype=torch.bfloat16),)
    text, _ = import_fx(make_fx(group_quant_ue8m0)(*args), args, strided=True)
    return read_linalg(text)


def test_group_quant_dataflow():
    from aic.targets.nvgpu.common.operators import match_group_quant
    from aic.targets.nvgpu.poly import build_gpu_module

    prog = _program()
    assert [s.bounds for s in prog.stmts if "reduction" in s.iters] == [[7, 7, 4, 128], [7, 7, 4]]
    match = match_group_quant(prog)
    assert match.problem == GroupQuantProblem(7, 3584)
    text, specs = build_gpu_module(prog, chip="sm_100a")
    assert len(specs) == 1 and "inline_asm" not in text
    assert prog.arrays == specs[0].arrays == [match.source, match.codes, match.scales]


@pytest.mark.parametrize("change", ["constant", "scale", "pack", "map", "init", "alias", "axis", "copy", "output", "partial"])
def test_reject_modified_graph(change):
    from aic.targets.nvgpu.common.operators import match_group_quant

    prog = _program()
    mag, zero, reduce, exp, inv, code, clear, pack = prog.stmts
    if change == "constant":
        prog.integer_constants[exp.body[-1][2][1]] = (int32, 22)
    elif change == "scale":
        code.body[1][2][1] = code.body[0][0]
    elif change == "pack":
        pack.body[-1][2][1] = pack.body[3][0]
    elif change == "map":
        inv.ins[0].dims[-1] = 1
    elif change == "init":
        prog.float_constants[zero.ins[0].scalar_ssa] = ("f32", 1.0)
    elif change == "alias":
        reduce.ins[0].array.alias_of = inv.out.array
    elif change == "axis":
        pack.index_axes[pack.body[0][0]] = 1
    elif change == "copy":
        prog.copies.append((mag.out.array, code.out.array.ssa))
    elif change == "output":
        clear.out.array.ssa = code.out.array.ssa
    else:
        prog.stmts.pop()
    with pytest.raises(PolyUnsupported):
        match_group_quant(prog)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_group_quant_tail_and_specials(monkeypatch):
    monkeypatch.setenv("AIC_QUANT_WARPS", "4")
    torch._dynamo.reset()
    x = torch.randn(7, 3584, dtype=torch.bfloat16, device="cuda")
    x[0, :128] = float("nan")
    x[0, 128:256] = 0
    x[0, 256:384] = 448
    x[0, 384:512] = 450
    x[1, ::256] = float("inf")
    x[2, ::256] = -float("inf")
    compiled = torch.compile(lambda a: group_quant_ue8m0(a), backend=aic.aic_backend, dynamic=False)
    codes, scales = compiled(x)
    ref, packed = group_quant_ue8m0(x)
    assert torch.equal(codes.view(torch.uint8), ref.view(torch.uint8))
    assert torch.equal(scales, packed)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_group_quant_fallback(monkeypatch):
    from aic.backend import _fw_compiler

    monkeypatch.setenv("AIC_QUANT_WARPS", "33")
    x = torch.randn(7, 3584, dtype=torch.bfloat16, device="cuda")
    gm = make_fx(group_quant_ue8m0)(x)
    fn = _fw_compiler(gm, [x])
    assert fn == gm.forward
    # Some profiler builds expose only the custom op's inner ATen events.
    # Count the exact overload at dispatch, including any accidental retries.
    from torch.utils._python_dispatch import TorchDispatchMode

    calls = []

    class ObserveQuant(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.fixture_fx.group_quant_ue8m0.default:
                calls.append(args[0])
            return func(*args, **(kwargs or {}))

    with ObserveQuant():
        codes, scales = fn(x)
    assert len(calls) == 1 and calls[0] is x
    ref, packed = group_quant_ue8m0(x)
    assert torch.equal(codes.view(torch.uint8), ref.view(torch.uint8))
    assert torch.equal(scales, packed)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_group_quant_strided_offset():
    from aic.backend import _fw_compiler

    base = torch.randn(7, 3600, dtype=torch.bfloat16, device="cuda")
    x = base[:, :3584]
    fn = _fw_compiler(make_fx(group_quant_ue8m0)(x), [x])
    for offset in (0, 1, 8):
        view = base[:, offset:offset + 3584]
        codes, scales = fn(view)
        ref, packed = group_quant_ue8m0(view)
        assert torch.equal(codes.view(torch.uint8), ref.view(torch.uint8))
        assert torch.equal(scales, packed)


@pytest.mark.parametrize("tokens,columns,warps,pdl,ahead", [
    (7, 3584, 7, True, 0),
    (4099, 3584, 7, False, 0),
    (8192, 8192, 8, True, 256),
    (32768, 3584, 7, True, 4),
    (32768, 4096, 8, True, 4),
])
def test_sm100_schedule(monkeypatch, tokens, columns, warps, pdl, ahead):
    monkeypatch.delenv("AIC_QUANT_WARPS", raising=False)
    problem = GroupQuantProblem(tokens, columns)
    schedule = group_quant_schedule(problem, sm100=True)
    assert (schedule.warps, schedule.pdl, schedule.prefetch_rows) == (warps, pdl, ahead)
    match = GroupQuantMatch(
        problem, Array("x", [tokens, columns], dtype=bfloat16),
        Array("q", [tokens, columns], dtype=float8_e4m3fn),
        Array("s", [tokens, problem.packs], dtype=int32, is_arg=True,
              strides=[1, (tokens + 3) // 4 * 4]),
    )
    assert lower_group_quant(match, schedule).prefetch_rows == ahead
    match.source.strides = [columns + 8, 1]
    assert lower_group_quant(match, schedule).prefetch_rows == 0
    assert not group_quant_schedule(problem).pdl


@pytest.mark.parametrize("schedule", [GroupQuantSchedule(1.5), GroupQuantSchedule(True),
                                      GroupQuantSchedule(4, prefetch_rows=1.5)])
def test_integer_quant_schedule(schedule):
    with pytest.raises(PolyUnsupported):
        lower_group_quant(_match(), schedule)


def test_prefetch_hint_rejects_negative_distance():
    with pytest.raises(PolyUnsupported, match="prefetch"):
        lower_group_quant(_match(), GroupQuantSchedule(4, sm100=True, prefetch_rows=-1))
    for distance, effective in ((0, 0), (2, 2), (7, 0)):
        schedule = GroupQuantSchedule(4, sm100=True, prefetch_rows=distance)
        assert lower_group_quant(_match(), schedule).prefetch_rows == effective
