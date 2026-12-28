from types import SimpleNamespace

import pytest

from aic.core.codegen.nvgpu.sm100.split_topk import lower_split_topk
from aic.problems.split_topk import SplitTopKProblem
from aic.targets.nvgpu.common.operators import match_split_topk
from aic.core.errors import PolyUnsupported
from aic.sched.nvgpu.sm100.split_topk import SplitTopKSchedule, split_topk_schedule


def operands(t, e, k):
    def tensor(*shape):
        return SimpleNamespace(shape=shape, align=16, strides=None)

    arrays = [tensor(t, e * 2), tensor(e), tensor(e), tensor(1), tensor(t, k), tensor(t, k), tensor(t, e)]
    for array, dtype in zip(arrays, ("bf16", "f32", "f32", "i32", "f32", "i32", "f32"), strict=True):
        array.dtype = dtype
    return arrays


@pytest.mark.parametrize("e,k", [(256, 1), (256, 12), (512, 10), (512, 12)])
@pytest.mark.parametrize("t", [1, 256, 257, 4099])
def test_row_plan(t, e, k):
    problem = SplitTopKProblem(t, e, k, True)
    schedule = split_topk_schedule(problem)
    plan = lower_split_topk(problem, schedule, operands(t, e, k))
    assert plan.block[0] == 32 * schedule.warps
    rows = 1 if schedule.cooperative else schedule.warps
    assert (plan.grid[0] - 1) * rows < t <= plan.grid[0] * rows
    assert plan.shared_bytes == (6144 if schedule.cooperative else 0)
    assert schedule.shortlist == min(k, 8)


def test_constraints():
    problem = SplitTopKProblem(1, 512, 10, True)
    arrays = operands(1, 512, 10)
    with pytest.raises(PolyUnsupported):
        lower_split_topk(problem, SplitTopKSchedule(1, 7), arrays)
    for schedule in (SplitTopKSchedule(33, 8), SplitTopKSchedule(1, 17)):
        with pytest.raises(PolyUnsupported):
            lower_split_topk(problem, schedule, arrays)
    arrays[1].align = 4
    with pytest.raises(PolyUnsupported):
        lower_split_topk(problem, split_topk_schedule(problem), arrays)


def test_inconsistent_tags():
    ins = [SimpleNamespace(array=a) for a in operands(1, 512, 10)[:4]]
    out = SimpleNamespace(array=object())
    prog = SimpleNamespace(stmts=[SimpleNamespace(tag=f"topk:{role}:k={k},renorm=1", ins=ins, out=out)
                                  for role, k in zip("wir", [10, 11, 10])])
    with pytest.raises(PolyUnsupported):
        match_split_topk(prog)


def router_program(e=512, k=10, normalize=True, regions=False, tokens=7):
    import torch

    from aic.targets.nvgpu.linalg import read_linalg
    from aic.importer import import_fx

    graph = torch.fx.Graph()
    args = tuple(graph.placeholder(name) for name in ("x", "bias", "scale", "valid"))
    graph.output(graph.call_function(torch.ops.fixture_fx.split_topk.default, (*args, k, normalize)))
    inputs = [torch.empty((tokens, 2 * e), dtype=torch.bfloat16), torch.empty(e), torch.empty(e),
              torch.empty(1, dtype=torch.int32)]
    text, _ = import_fx(torch.fx.GraphModule({}, graph), inputs, compute_regions=regions)
    return read_linalg(text)


@pytest.mark.parametrize("role", ["scores", "choice", "rank", "winner", "gather", "sum", "normalize", "weights", "ids"])
def test_reject_wrong_result_with_valid_tags(role):
    prog = router_program()
    assert match_split_topk(prog)["renorm"]
    st = next(st for st in prog.stmts if getattr(st, "tag", None) == f"topk:{role}")
    st.yield_name = st.out_arg
    with pytest.raises(PolyUnsupported):
        match_split_topk(prog)


def test_reject_wrong_binding_or_reduction():
    for change in ("capture", "constant", "indexing", "output", "predicate"):
        prog = router_program()
        stages = {getattr(st, "tag", None): st for st in prog.stmts}
        if change == "capture":
            stages["topk:weights"].captures = (prog.arrays[1],)
        elif change == "constant":
            prog.consts.pop()
        elif change == "indexing":
            stages["topk:rank"].ins[1].dims = [0, 1]
        elif change == "output":
            stages["topk:ids"].out.array.ssa = stages["topk:weights"].out.array.ssa
        else:
            body = stages["topk:rank"].body
            i = next(i for i, op in enumerate(body) if op[1] == "arith.cmpi")
            body[i] = (*body[i][:3], "changed")
        with pytest.raises(PolyUnsupported):
            match_split_topk(prog)


@pytest.mark.parametrize("e,k,chip", [(128, 10, "sm_100a"), (512, 13, "sm_100a"), (512, 10, "sm_80")])
def test_semantics_outside_schedule(e, k, chip):
    from aic.targets.nvgpu.poly import build_gpu_module

    prog = router_program(e, k, False)
    assert match_split_topk(prog)["renorm"] is False
    with pytest.raises(PolyUnsupported):
        build_gpu_module(prog, chip=chip)


def test_cooperative_plan_constraints():
    problem = SplitTopKProblem(7, 512, 10, True)
    arrays = operands(7, 512, 10)
    with pytest.raises(PolyUnsupported):
        lower_split_topk(problem, SplitTopKSchedule(1, 8, True), arrays)
    arrays[5].strides = [11, 1]
    with pytest.raises(PolyUnsupported):
        lower_split_topk(problem, split_topk_schedule(problem), arrays)


def test_compute_region_keeps_all_results():
    from dataclasses import replace

    prog = router_program(regions=True)
    group, = prog.groups
    assert match_split_topk(prog)["k"] == 10
    prog.groups[0] = replace(group, outputs=group.outputs[:2])
    with pytest.raises(PolyUnsupported):
        match_split_topk(prog)


@pytest.mark.parametrize("regions", [False, True])
def test_build_from_extracted_router_without_importer(monkeypatch, regions):
    import aic.importer
    from aic.targets.nvgpu.poly import build_gpu_module

    prog = router_program(regions=regions)

    def forbidden(*args, **kwargs):
        pytest.fail("matching extracted routing must not re-enter FX import")

    monkeypatch.setattr(aic.importer, "import_fx", forbidden)
    monkeypatch.setattr(aic.importer.driver, "import_fx", forbidden)
    _, specs = build_gpu_module(prog, chip="sm_100a")
    assert len(specs) == 1 and specs[0].name.endswith("_split_topk")
    assert [a.ssa for a in specs[0].arrays] == [name for name, _ in prog.func_args]


@pytest.mark.parametrize("regions", [False, True])
@pytest.mark.parametrize("mutation", ["abi", "bias", "scale", "tie", "axis", "init"])
def test_router_rejects_wrong_source_or_order(regions, mutation):
    from aic.targets.nvgpu.poly import build_gpu_module

    prog = router_program(regions=regions)
    stages = {getattr(st, "tag", None): st for st in prog.stmts}
    rank = stages["topk:rank"]
    if mutation == "abi":
        prog.func_args[1], prog.func_args[2] = prog.func_args[2], prog.func_args[1]
    elif mutation == "bias":
        stages["topk:choice"].ins[1].array = prog.arrays[2]
    elif mutation == "scale":
        weights = stages["topk:weights"]
        weights.captures = (prog.arrays[1],)
        extract = next(op for op in weights.body if op[1] == "tensor.extract")
        extract[2][0] = "%" + prog.arrays[1].name
    elif mutation == "tie":
        i = next(i for i, op in enumerate(rank.body) if op[1] == "arith.cmpi")
        *fields, attrs = rank.body[i]
        rank.body[i] = (*fields, attrs.replace("predicate = 6", "predicate = 8"))
    elif mutation == "axis":
        rank.index_axes[next(iter(rank.index_axes))] = 1
    else:
        prog.stmts[2].ins[0].scalar_ssa = next(name for name, (_, n) in prog.integer_constants.items() if n == -1)
    with pytest.raises(PolyUnsupported):
        build_gpu_module(prog, chip="sm_100a")


@pytest.mark.parametrize("tokens,k", [(1, 10), (1, 1), (7, 1)])
@pytest.mark.parametrize("normalize", [False, True])
def test_folded_singleton_indices(tokens, k, normalize):
    prog = router_program(k=k, normalize=normalize, tokens=tokens)
    assert match_split_topk(prog)["k"] == k


def test_vector_policy_is_frozen_at_selection(monkeypatch):
    problem = SplitTopKProblem(1, 256, 4, True)
    arrays = operands(1, 256, 4)
    monkeypatch.setenv("AIC_VEC", "1")
    schedule = split_topk_schedule(problem)
    monkeypatch.setenv("AIC_VEC", "0")
    assert lower_split_topk(problem, schedule, arrays).vectorized
    assert not lower_split_topk(problem, split_topk_schedule(problem), arrays).vectorized
