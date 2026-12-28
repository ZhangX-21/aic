"""The TP4 counter advances once per epilogue warp, even for a partial tile."""
from dataclasses import replace

import pytest

from aic.core.codegen.nvgpu.sm100.projection.gate_up import emit_projection
from aic.core.codegen.nvgpu.sm100.projection.lowering import DOWN_SLOT_BYTES, DOWN_UNITS, lower_projection
from aic.problems.mlp.projection import DownAllReduceProblem
from aic.module.mlp.projection import DownAllReduce
from aic.core.errors import PolyUnsupported


@pytest.mark.parametrize("rows", [1, 8])
@pytest.mark.parametrize("quant_in", [True, False])
def test_down_collective(rows, quant_in):
    problem = DownAllReduceProblem(rows, quant_in)
    plan = lower_projection(problem)
    _, _, grid, _, shared = emit_projection(plan)
    assert grid[0] * (plan.schedule.tile_rows // 8) == DOWN_UNITS == 512
    assert DOWN_SLOT_BYTES == 65536
    assert shared <= 227 * 1024
    with pytest.raises(PolyUnsupported):
        emit_projection(replace(plan, schedule=replace(plan.schedule, grid=64)))


@pytest.mark.parametrize("rows", [0, 9, True])
def test_down_collective_bounds(rows):
    with pytest.raises(PolyUnsupported):
        lower_projection(DownAllReduceProblem(rows))


def test_workspace_required():
    with pytest.raises(ValueError):
        DownAllReduce(1, None)


@pytest.mark.parametrize("regions", [True, False])
@pytest.mark.parametrize("rows", [1, 3, 8])
@pytest.mark.parametrize("role", ["down_fp8", "down_bf16"])
def test_local_down_match(rows, role, regions):
    from aic.targets.nvgpu.linalg import read_linalg
    from aic.targets.nvgpu.common.contracts import match_projection
    from aic.importer.projection import import_projection

    program = read_linalg(import_projection(role, rows, 4096, 3584, compute_regions=regions))
    assert match_projection(program, role) == DownAllReduceProblem(rows, role == "down_bf16")
    program.stmts.append(program.stmts[-1])
    with pytest.raises(PolyUnsupported):
        match_projection(program, role)
    program.stmts.pop()
    if role == "down_bf16":
        program.stmts[4].captures = ()
    else:
        program.stmts[-2].ins[1].array = program.stmts[-2].ins[2].array
    with pytest.raises(PolyUnsupported):
        match_projection(program, role)


@pytest.mark.parametrize("targets", [(16, 32), (16, 16, 32, 48), (16, 32, 48, 65)])
def test_invalid_down_peers(targets):
    from aic.core.implementations import implementations

    with pytest.raises(ValueError, match="peer addresses"):
        implementations.bind("down_allreduce", backend="nvgpu", route="kernel", exact=True,
                             problem=DownAllReduceProblem(2), targets=targets, local=64)


@pytest.mark.parametrize("regions", [True, False])
@pytest.mark.parametrize("axis", [0, 1])
def test_down_rejects_disguised_lookup_axis(regions, axis):
    from aic.targets.nvgpu.linalg import read_linalg
    from aic.targets.nvgpu.common.contracts import match_projection
    from aic.importer.projection import import_projection

    text = import_projection("down_bf16", 3, 4096, 3584, compute_regions=regions)
    marker = f"linalg.index {axis} : index"
    assert text.count(marker) == 1
    changed = text.replace(marker, f"linalg.index {1 - axis} {{test.dim = {axis} : i64}} : index")
    program = read_linalg(changed)
    with pytest.raises(PolyUnsupported):
        match_projection(program, "down_bf16")
