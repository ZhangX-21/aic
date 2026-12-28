import pytest

from aic.problems.mla.combine import MlaCombineProblem
from aic.core.codegen.nvgpu.sm100.mla.core_lowering import lower_combine


@pytest.mark.parametrize("tiles,lane", [(32, 0), (65, 0), (33, -1), (34, 32)])
def test_invalid(tiles, lane):
    with pytest.raises(ValueError):
        lower_combine(MlaCombineProblem(6, tiles), lane)


def test_grid():
    assert lower_combine(MlaCombineProblem(6, 34)).grid == (6, 16, 4)


@pytest.mark.parametrize("batch,tiles", [(0, 34), (4097, 64)])
def test_index_bounds(batch, tiles):
    with pytest.raises(ValueError):
        lower_combine(MlaCombineProblem(batch, tiles))


def test_last_element_fits_signed_index():
    plan = lower_combine(MlaCombineProblem(4096, 64))
    assert plan.block == (64, 1, 1)
    assert plan.grid == (4096, 16, 4)


@pytest.mark.parametrize("tiles", [33, 34, 63, 64])
def test_column_mapping(tiles):
    plan = lower_combine(MlaCombineProblem(8, tiles))
    assert plan.paired_columns == (tiles == 64)


@pytest.mark.parametrize("regions", [False, True])
@pytest.mark.parametrize("tiles", [33, 34, 63, 64])
def test_direct_merge(regions, tiles):
    from aic.targets.nvgpu.linalg import read_linalg
    from aic.targets.nvgpu.common.contracts import match_merge
    from aic.importer.attention import import_combine
    from aic.core.errors import PolyUnsupported

    text = import_combine(6, tiles, regions=regions, direct=True)
    program = read_linalg(text)
    assert match_merge(program, direct=True) == (6, tiles)
    with pytest.raises(PolyUnsupported):
        match_merge(program, direct=False)
    with pytest.raises(PolyUnsupported):
        match_merge(read_linalg(import_combine(6, tiles, regions=regions)), direct=True)
    with pytest.raises(PolyUnsupported):
        match_merge(read_linalg(text.replace("arith.divf", "arith.mulf")), direct=True)
    program.stmts.append(program.stmts[-1])
    with pytest.raises(PolyUnsupported):
        match_merge(program, direct=True)


def test_closed_merge():
    from aic.targets.nvgpu.linalg import read_linalg
    from aic.targets.nvgpu.common.contracts import match_merge
    from aic.importer.attention import import_combine
    from aic.core.errors import PolyUnsupported

    source = import_combine(1, 33, regions=True, direct=True)
    program = read_linalg(source)
    program.stmts[-1].nondefault_arith.add(program.stmts[-1].body[3][0])
    with pytest.raises(PolyUnsupported):
        match_merge(program, direct=True)
    program = read_linalg(source)
    program.stmts[3].out.array = program.stmts[0].out.array
    with pytest.raises(PolyUnsupported):
        match_merge(program, direct=True)
