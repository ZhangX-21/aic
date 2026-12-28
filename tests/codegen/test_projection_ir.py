"""Run each projection independently with pytest -k <role>."""
from dataclasses import replace

import pytest

from aic.core.codegen.nvgpu.sm100.projection.lowering import bind_projection, lower_projection, lower_wk_proj
from aic.targets.nvgpu.linalg import read_linalg
from aic.targets.nvgpu.common.contracts import match_projection
from aic.importer.projection import import_projection
from aic.core.errors import PolyUnsupported
from aic.problems.mla.projection import MLA_SHAPES


SHAPES = {"wk": (192, 4096), **MLA_SHAPES}


def program(role, regions, rows=3):
    return read_linalg(import_projection(role, rows, *SHAPES[role], compute_regions=regions))


@pytest.mark.parametrize("regions", [False, True])
@pytest.mark.parametrize("role", SHAPES)
@pytest.mark.parametrize("rows", [1, 2, 8, 9])
def test_projection(role, regions, rows):
    prog = program(role, regions, rows)
    assert len(prog.groups) == int(regions)
    problem = match_projection(prog, role)
    if role == "wk":
        if rows in (2, 9):
            with pytest.raises(ValueError):
                lower_wk_proj(problem)
        else:
            assert lower_wk_proj(problem).panels == 16
    elif rows == 9:
        with pytest.raises(PolyUnsupported):
            lower_projection(problem)
    else:
        plan = lower_projection(problem)
        assert plan.threads <= 1024
        assert plan.phases * plan.schedule.split_k * 256 == SHAPES[role][1]


@pytest.mark.parametrize("role", SHAPES)
@pytest.mark.parametrize("regions", [False, True])
@pytest.mark.parametrize("fault", ["copy", "consumer", "round", "axis", "zero", "dtype", "source", "output"])
def test_reject(role, regions, fault):
    prog = program(role, regions)
    init, dot, *_, cast = prog.stmts
    if fault == "copy":
        prog.copies.append((cast.out.array, cast.out.array.ssa))
    elif fault == "consumer":
        prog.stmts.append(cast)
    elif fault == "round":
        cast.yield_name = cast.in_args[0]
    elif fault == "axis":
        dot.ins[1].dims[0] = 0
    elif fault == "zero":
        prog.float_constants[init.ins[0].scalar_ssa] = ("f32", 1.)
    elif fault == "dtype":
        dot.ins[0].array.dtype = "f32"
    elif fault == "source":
        dot.body[-1][2][1] = dot.body[0][0]
    elif fault == "output":
        cast.out.array.ssa = "%a0"
    with pytest.raises(PolyUnsupported):
        match_projection(prog, role)


@pytest.mark.parametrize("fault", ["weight", "scale", "shift", "region", "result", "sum"])
def test_mxfp8_reject(fault):
    prog = program("gate", True)
    _, dot, _, combine, cast = prog.stmts
    if fault == "weight":
        dot.ins[1].array.alias_of = dot.ins[0].array.alias_of
    elif fault == "scale":
        combine.ins[1].array = combine.ins[2].array
    elif fault == "shift":
        prog.integer_constants.clear()
    elif fault == "region":
        prog.groups[0] = replace(prog.groups[0], origin="q_b")
    elif fault == "result":
        prog.groups[0] = replace(prog.groups[0], outputs=(cast.out.array,) * 2)
    elif fault == "sum":
        cast.ins[0].array = dot.out.array
    with pytest.raises(PolyUnsupported):
        match_projection(prog, "gate")


def test_bad_phase():
    p = match_projection(program("gate", True), "gate")
    with pytest.raises(PolyUnsupported):
        bind_projection(p, replace(lower_projection(p).schedule, split_k=8))


def test_wk_padded():
    p = match_projection(read_linalg(import_projection("wk", 4, 192, 4096, stride=4104)), "wk")
    assert lower_wk_proj(p).problem.stride == 4104


@pytest.mark.parametrize("role", SHAPES)
@pytest.mark.parametrize("regions", [False, True])
def test_wrong_geometry_still_has_semantics(role, regions):
    n, k = SHAPES[role]
    text = import_projection(role, 1, n + 1, k, compute_regions=regions)
    problem = match_projection(read_linalg(text), role)
    if role == "wk":
        with pytest.raises(ValueError):
            lower_wk_proj(problem)
    else:
        with pytest.raises(PolyUnsupported):
            lower_projection(problem)


@pytest.mark.parametrize("role", SHAPES)
def test_module_reads_program(monkeypatch, role):
    from aic.targets.nvgpu import linalg
    from aic.targets.nvgpu.common.contracts import projection_problem

    monkeypatch.setenv("AIC_COMPUTE_REGIONS", "1")
    read = linalg.read_linalg

    def corrupt(text):
        prog = read(text)
        assert len(prog.groups) == 1
        prog.stmts[-1].ins[0].dims.reverse()
        return prog

    monkeypatch.setattr(linalg, "read_linalg", corrupt)
    with pytest.raises(PolyUnsupported):
        projection_problem(role, 4, *SHAPES[role])


@pytest.mark.parametrize("regions", [True, False])
@pytest.mark.parametrize("role", ["local_down_bf16", "local_down_fp8"])
def test_local_down(role, regions):
    from aic.problems.mlp.projection import DownProblem

    p = read_linalg(import_projection(role, 4, 4096, 3584, compute_regions=regions))
    assert match_projection(p, role) == DownProblem(4, role.endswith("bf16"))
    p.stmts[-2].ins[1].dims[0] = 0
    with pytest.raises(PolyUnsupported):
        match_projection(p, role)


def test_projection_budget():
    from aic.problems.mlp.projection import DownAllReduceProblem, DownProblem

    p = DownProblem(4)
    assert lower_projection(p).blocks == 128
    assert lower_projection(p, sm_budget=64).blocks == 64
    for problem, budget in ((p, 0), (p, True), (DownAllReduceProblem(4), 64)):
        with pytest.raises(PolyUnsupported):
            lower_projection(problem, sm_budget=budget)


@pytest.mark.parametrize("role", ["gate_up_bf16", "gate_up_fp8"])
def test_gate_up_order(role):
    from aic.problems.mlp.projection import GateUpProblem

    p = read_linalg(import_projection(role, 4, 7168, 4096, compute_regions=True))
    assert match_projection(p, role) == GateUpProblem(4, role.endswith("bf16"))
    group = p.groups[0]
    p.groups[0] = replace(group, attrs=(("halves", "up,gate"),))
    with pytest.raises(PolyUnsupported):
        match_projection(p, role)
    p.groups[0] = group
    p.stmts[-2].ins[2].dims.reverse()
    with pytest.raises(PolyUnsupported):
        match_projection(p, role)


@pytest.mark.parametrize("regions", [False, True])
@pytest.mark.parametrize("role,n,k", [
    ("hca_qup", 8192, 1024), ("hca_gate", 2048, 1024), ("hca_wob", 4096, 2048),
    ("tail_gate", 4096, 1024), ("tail_output", 4096, 4096),
])
def test_fixed_projection(role, n, k, regions):
    p = read_linalg(import_projection(role, 3, n, k, compute_regions=regions))
    problem = match_projection(p, role)
    assert (problem.rows, problem.outputs, problem.features) == (3, n, k)
    with pytest.raises(PolyUnsupported):
        match_projection(p, "hca_gate" if role != "hca_gate" else "hca_qup")
    p.stmts[-1].ins[0].dims.reverse()
    with pytest.raises(PolyUnsupported):
        match_projection(p, role)
