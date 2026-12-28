import pytest

from aic.core.codegen.nvgpu.sm100.hca.woa_lowering import RingPlan, ring_layout


@pytest.mark.parametrize("slot_bytes", [18432, 19456])
@pytest.mark.parametrize("stages,slots", [(2, 4), (4, 2), (8, 1)])
def test_ring_regions(slot_bytes, stages, slots):
    plan = RingPlan(slot_bytes, slots, stages, stages - 1, 32 // slots)
    layout = plan.layout
    assert layout.full == slot_bytes * 8
    assert layout.empty == layout.full + 8 * stages
    assert layout.done == layout.empty + 8 * stages
    assert layout.slot == layout.done + 8
    assert plan.shared == layout.slot + 8 + 1024


@pytest.mark.parametrize("args", [
    (19456, 2, 4, 0, 16), (19456, 2, 4, 4, 16), (1024, 1, 16, 8, 32),
    (19456, 2, 3, 1, 16), (19456, 2, 8, 1, 16), (19457, 2, 4, 1, 16),
    (19456, 2, 4, True, 16), (19456, 0, 4, 1, 16), (19456, 2, 4, 1, 0),
    (19456, 2, 4, 1, 2**31),
])
def test_ring_invalid(args):
    with pytest.raises(ValueError):
        RingPlan(*args)


def test_ring_requires_complete_stages():
    with pytest.raises(ValueError):
        ring_layout(19456, 7, 4)
