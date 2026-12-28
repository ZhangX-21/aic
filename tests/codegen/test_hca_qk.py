import pytest

from aic.problems.hca.qk import QkProblem
from aic.core.codegen.nvgpu.sm100.hca.lowering import lower_qk


def test_qk_tile():
    plan = lower_qk(QkProblem(64, 16, 512))
    assert plan.threads == 128
    assert plan.shared_bytes == 83008


@pytest.mark.parametrize("shape", [(64.0, 16, 512), (32, 16, 512), (64, 8, 512), (64, 32, 512), (64, 16, 256)])
def test_reject_incompatible_tile(shape):
    with pytest.raises(ValueError):
        lower_qk(QkProblem(*shape))


@pytest.mark.parametrize("regions", [False, True])
def test_qk_graph(regions):
    from aic.targets.nvgpu.common.hca_qk import match_qk
    from aic.importer.hca.qk import import_qk
    from aic.core.errors import PolyUnsupported

    for shape in ((64, 16, 512), (63, 16, 512), (65, 16, 512),
                  (64, 15, 512), (64, 17, 512), (64, 16, 511), (64, 16, 513)):
        problem = QkProblem(*shape)
        source = import_qk(problem, regions=regions)
        matched = match_qk(source, regions=regions)
        assert matched == problem
        if shape != (64, 16, 512):
            with pytest.raises(ValueError):
                lower_qk(matched)

    source = import_qk(QkProblem(64, 16, 512), regions=regions)
    store, = (line for line in source.splitlines() if "materialize_in_destination" in line)
    for bad in (source.replace(store, ""), source.replace(store, store + "\n" + store),
                source.replace("0.0 : f32", "1.0 : f32"),
                source.replace("math.fma %r1, %r2", "math.fma %r1, %r1"),
                source.replace("linalg.yield %r3", "linalg.yield %bbarg3")):
        assert bad != source
        with pytest.raises(PolyUnsupported):
            match_qk(bad, regions=regions)
