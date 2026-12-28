import pytest

from aic.problems.hca.postmix import HcaPostmixProblem
from aic.core.codegen.nvgpu.sm100.hca.lowering import lower_postmix


@pytest.mark.parametrize("gm", [False, True])
def test_padding(gm):
    plan = lower_postmix(HcaPostmixProblem(17, 8, gm), 152)
    assert plan.grid == 98 and plan.padding_blocks == 30 and plan.single_item
    assert plan.codes == ((8, 17, 4096) if gm else (17, 8, 4096))
    assert plan.scales == (256, 128)


def test_grid_stride():
    p = HcaPostmixProblem(6, 4, True)
    assert not lower_postmix(p, 152, grid=8).single_item
    assert not lower_postmix(p, 2).single_item


@pytest.mark.parametrize("groups", [0, 3, 128])
def test_invalid(groups):
    with pytest.raises(ValueError):
        lower_postmix(HcaPostmixProblem(1, groups, False), 152)


def test_exact_grid_and_aligned_rows():
    exact = lower_postmix(HcaPostmixProblem(1, 4, True), 152, grid=4)
    assert exact.single_item and exact.grid == 4 and exact.padding_blocks == 0
    aligned = lower_postmix(HcaPostmixProblem(16, 8, True), 152)
    assert aligned.single_item and aligned.grid == 64 and aligned.padding_blocks == 0


@pytest.mark.parametrize("tokens,grid", [(0, None), (32769, None), (1, 5), (1, 0)])
def test_invalid_grid(tokens, grid):
    with pytest.raises(ValueError):
        lower_postmix(HcaPostmixProblem(tokens, 8, True), 152, grid=grid)


@pytest.mark.parametrize("regions", [False, True])
@pytest.mark.parametrize("gm", [False, True])
@pytest.mark.parametrize("groups", [4, 8])
def test_postmix_layout_and_dataflow(regions, gm, groups):
    from aic.targets.nvgpu.common.hca_postmix import match_postmix
    from aic.importer.hca.postmix import import_postmix
    from aic.core.errors import PolyUnsupported

    # Square leading dimensions cannot disambiguate the two storage orders.
    problem = HcaPostmixProblem(groups, groups, gm)
    source = import_postmix(problem, 256, regions=regions)
    assert match_postmix(source, regions=regions) == problem
    q, sf = [line for line in source.splitlines() if "materialize_in_destination" in line]
    for bad in (source.replace(q, ""), source.replace(sf, ""), source.replace(q, q + "\n" + q),
                source.replace("math.exp2", "math.exp"), source.replace("math.ceil", "math.floor"),
                source.replace("constant 448 : index", "constant 446 : index"),
                source.replace("constant 0 : i8", "constant 1 : i8")):
        assert bad != source
        with pytest.raises(PolyUnsupported):
            match_postmix(bad, regions=regions)


@pytest.mark.parametrize("tokens,groups", [(6, 2), (32769, 8)])
def test_postmix_semantics_outside_schedule(tokens, groups):
    from aic.targets.nvgpu.common.hca_postmix import match_postmix
    from aic.importer.hca.postmix import import_postmix

    problem = HcaPostmixProblem(tokens, groups, False)
    matched = match_postmix(import_postmix(problem, 256, regions=True), regions=True)
    assert matched == problem
    with pytest.raises(ValueError):
        lower_postmix(matched, 148)


def test_postmix_padding_wave_and_stagger():
    plan = lower_postmix(HcaPostmixProblem(33, 4, True), 148)
    assert plan.grid == 132 and not plan.padding_blocks and plan.single_item
    for gm in (False, True):
        plan = lower_postmix(HcaPostmixProblem(32, 4, gm), 148)
        assert plan.stagger == (not gm)
