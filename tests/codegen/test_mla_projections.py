from dataclasses import replace

import pytest

from aic.core.codegen.nvgpu.sm100.projection.lowering import lower_projection
from aic.problems.mla.projection import MLA_SHAPES, MlaProjectionProblem
from aic.core.errors import PolyUnsupported


@pytest.mark.parametrize("role", MLA_SHAPES)
@pytest.mark.parametrize("m", range(1, 9))
def test_geometry(role, m):
    p = MlaProjectionProblem(m, role, *MLA_SHAPES[role])
    plan = lower_projection(p)
    tile = plan.schedule
    assert p.outputs % tile.tile_rows == 0
    assert p.features % (tile.split_k * 256) == 0
    assert plan.shared["total"] <= 227 * 1024
    assert (tile.tile_rows, tile.split_k) == ((16, 8) if role == "qkv_a" else (32, 4))


@pytest.mark.parametrize("kwargs", [
    dict(rows=0), dict(rows=True), dict(rows=9), dict(role="down"), dict(features=4096), dict(outputs=4096)
])
def test_invalid(kwargs):
    with pytest.raises(PolyUnsupported):
        lower_projection(replace(MlaProjectionProblem(6, "wq_b", 8192, 1024), **kwargs))


@pytest.mark.parametrize("m", range(1, 9))
def test_output_phase_loop(m):
    problem = MlaProjectionProblem(m, "oproj", 4096, 4096)
    default = lower_projection(problem)
    loop = lower_projection(problem, rolled=True)
    assert not default.schedule.rolled
    assert loop.schedule == replace(default.schedule, rolled=True)
    assert loop.shared == default.shared


@pytest.mark.parametrize("role,flag", [("oproj", 1), ("oproj", None), ("q_b", True), ("gate", True)])
def test_invalid_loop(role, flag):
    with pytest.raises(PolyUnsupported):
        lower_projection(MlaProjectionProblem(6, role, *MLA_SHAPES[role]), rolled=flag)
