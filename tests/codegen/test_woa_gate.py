"""WoAGate composes the three standalone projections without a second graph."""
from dataclasses import replace

import pytest

from aic.targets.nvgpu.common.contracts import match_projection
from aic.targets.nvgpu.linalg import read_linalg
from aic.problems.hca.projection import GateProblem, WoBProblem
from aic.importer.projection import import_projection
from aic.module.hca.woa import WoAGate
from aic.core.errors import PolyUnsupported
from aic.core.codegen.nvgpu.sm100.projection.lowering import bind_projection
from aic.sched.nvgpu.sm100.projection.select import projection_schedule


@pytest.mark.parametrize("regions", [False, True])
@pytest.mark.parametrize("role,spec", [("hca_gate", GateProblem), ("hca_wob", WoBProblem)])
@pytest.mark.parametrize("rows", [1, 6, 8, 9])
def test_gated_projection_contract(regions, role, spec, rows):
    expected = spec(rows)
    source = import_projection(role, rows, expected.outputs, expected.features, compute_regions=regions)
    prog = read_linalg(source)
    assert match_projection(prog, role) == expected
    if rows == 9:
        with pytest.raises(PolyUnsupported):
            projection_schedule(expected)
    else:
        schedule = projection_schedule(expected)
        assert bind_projection(expected, schedule).schedule.split_k == 4
        with pytest.raises(PolyUnsupported, match="ordered"):
            bind_projection(expected, replace(schedule, split_k=2))

    # Scale decoding, rounding, sigmoid and gated quantization must all
    # survive independently of the former combined graph.
    for st in prog.stmts:
        body = st.body
        if body:
            st.body = []
            with pytest.raises(PolyUnsupported):
                match_projection(prog, role)
            st.body = body
    prog.stmts.append(prog.stmts[-1])
    with pytest.raises(PolyUnsupported):
        match_projection(prog, role)


def test_woa_gate_public_bounds():
    with pytest.raises(PolyUnsupported):
        WoAGate(9)
    with pytest.raises(ValueError):
        WoAGate(0)
