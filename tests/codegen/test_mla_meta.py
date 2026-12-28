import pytest

from aic.problems.mla.meta import MetaProblem
from aic.core.codegen.nvgpu.sm100.mla.cache_lowering import lower_meta, lower_expand


def test_meta():
    assert lower_expand(0).blocks == 0
    assert lower_meta(MetaProblem(1, 257, 128, 64)).blocks == 3
    assert lower_meta(MetaProblem(64, 60, 128, 64)).blocks == 64
    for page in (-1, 0, 3):
        with pytest.raises(ValueError):
            lower_meta(MetaProblem(1, 1, 128, page))


@pytest.mark.parametrize("rows,live,w", [(True, 1, 128), (1, -1, 128), (1, 0, 129), (2**24, 0, 1)])
def test_invalid_window(rows, live, w):
    with pytest.raises(ValueError):
        lower_meta(MetaProblem(rows, live, w, 64))


@pytest.mark.parametrize("batch", [-1, True, 2**31])
def test_invalid_batch(batch):
    with pytest.raises(ValueError):
        lower_expand(batch)
