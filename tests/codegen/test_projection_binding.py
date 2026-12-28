"""Projection dispatch and direct binding contracts."""
from dataclasses import replace

import pytest

from aic.core.codegen.nvgpu.sm100.projection import lowering as projection_lowering
from aic.core.codegen.nvgpu.sm100.projection.lowering import bind_projection, lower_projection
from aic.core.implementations import implementations
from aic.targets.nvgpu.sm100 import down
from aic.core.errors import PolyUnsupported
from aic.problems.hca.projection import GateProblem, QUpProblem, WoBProblem
from aic.problems.mla.projection import MLA_SHAPES, MlaProjectionProblem, TailGateProblem, TailOutputProblem
from aic.problems.mlp.projection import DownAllReduceProblem, DownProblem, GateUpProblem
from aic.sched.nvgpu.sm100.projection.select import projection_schedule


@pytest.mark.parametrize("role", MLA_SHAPES)
@pytest.mark.parametrize("rolled", [False, True])
def test_mla_binding(monkeypatch, role, rolled):
    problem = MlaProjectionProblem(6, role, *MLA_SHAPES[role])
    monkeypatch.setattr(down, "bind_projection", lambda p, **opts: (p, opts))
    bound = implementations.bind("mla_projection", backend="nvgpu", route="kernel", exact=True,
                                 problem=problem, rolled=rolled)
    assert bound == (problem, {"rolled": rolled})


@pytest.mark.parametrize("problem", [DownAllReduceProblem(1), GateProblem(1)])
def test_mla_declines_other_projections(problem):
    assert implementations.bind("mla_projection", backend="nvgpu", route="kernel", exact=True,
                                problem=problem) is None


def test_hca_budget():
    from aic.sched.nvgpu.sm100.hca.projection import supports_query_budget

    assert supports_query_budget(120, 152)
    assert not any(supports_query_budget(sms, 152) for sms in (0, 119, 121, True))


def test_local_projection_does_not_absorb_communication(monkeypatch):
    monkeypatch.setattr(down, "bind_projection", lambda p, **opts: p)
    bind = lambda p: implementations.bind("local_projection", backend="nvgpu", route="kernel", exact=True, problem=p)
    local = GateProblem(1)
    assert bind(local) is local
    assert bind(DownAllReduceProblem(1)) is None


@pytest.mark.parametrize("rows,quant_in,stages", [(4, True, 4), (5, True, 3), (5, False, 4)])
def test_gate_up_staging(rows, quant_in, stages):
    schedule = projection_schedule(GateUpProblem(rows, quant_in), sm_budget=120)
    assert (schedule.grid, schedule.stages) == (120, stages)


def test_projection_dispatch_requires_a_known_problem():
    with pytest.raises(PolyUnsupported, match="unsupported projection"):
        projection_schedule(object())


@pytest.mark.parametrize("problem", [
    GateUpProblem(1, True), DownProblem(1), DownAllReduceProblem(1), QUpProblem(1),
    GateProblem(1), WoBProblem(1), TailGateProblem(1), TailOutputProblem(1),
])
def test_direct_binding_checks_problem_before_tiling(problem):
    schedule = projection_schedule(problem)
    # The wrong dimensions still satisfy tile and K phase divisibility.
    for invalid in (replace(problem, rows=9), replace(problem, rows=True),
                    replace(problem, quant_in=1), replace(problem, outputs=problem.outputs + 32),
                    replace(problem, features=problem.features * 2)):
        with pytest.raises(PolyUnsupported) as auto:
            lower_projection(invalid)
        with pytest.raises(PolyUnsupported) as explicit:
            bind_projection(invalid, schedule)
        assert str(explicit.value) == str(auto.value)


@pytest.mark.parametrize("problem", [
    QUpProblem(1, True), GateProblem(1, True), WoBProblem(1, False),
    TailGateProblem(1, True), TailOutputProblem(1, False),
    GateUpProblem(1, True, outputs=7168.0), object(),
])
def test_direct_binding_rejects_invalid_inputs(problem):
    with pytest.raises(PolyUnsupported):
        bind_projection(problem, projection_schedule(QUpProblem(1)))


def test_direct_binding_preserves_custom_schedule(monkeypatch):
    problem = QUpProblem(1)
    schedule = replace(lower_projection(problem).schedule, grid=64, tile_rows=16, stages=3)

    def unexpected_selection(*args, **kwargs):
        pytest.fail("explicit binding must not select a schedule")

    monkeypatch.setattr(projection_lowering, "projection_schedule", unexpected_selection)
    assert bind_projection(problem, schedule).schedule is schedule
    with pytest.raises(PolyUnsupported):
        bind_projection(replace(problem, rows=9), schedule)


@pytest.mark.parametrize("problem", [QUpProblem(1), GateUpProblem(1, False)])
def test_direct_binding_accepts_complete_custom_phases(problem):
    schedule = replace(projection_schedule(problem), split_k=2)
    assert bind_projection(problem, schedule).phases == problem.features // 512


def test_direct_binding_checks_collective_and_mla_constraints():
    down = DownAllReduceProblem(1)
    with pytest.raises(PolyUnsupported, match="four ranks"):
        bind_projection(replace(down, world=2), projection_schedule(down))
    mla = MlaProjectionProblem(1, "q_b", *MLA_SHAPES["q_b"])
    with pytest.raises(PolyUnsupported, match="geometry"):
        bind_projection(replace(mla, outputs=8192), projection_schedule(mla))
    with pytest.raises(PolyUnsupported, match="loop"):
        bind_projection(mla, replace(projection_schedule(mla), rolled=True))


def test_shared_layout_is_an_independent_read_only_snapshot():
    plan = lower_projection(QUpProblem(1))
    layout = dict(plan.shared)
    copied = replace(plan, shared=layout)
    layout["total"] = 0
    assert copied.shared["total"] == plan.shared["total"] > 0
    with pytest.raises(TypeError):
        plan.shared["bars_off"] = 0
