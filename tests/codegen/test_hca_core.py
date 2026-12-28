"""The ordinary core requires the whole tile grid to fit at once."""
import pytest

from aic.problems.hca.core import CoreProblem
from aic.core.codegen.nvgpu.sm100.hca.lowering import lower_core


V4 = CoreProblem(3, 128 * 584, 18, 64 * 584)


@pytest.mark.parametrize("blocks", [108, 128, 152])
def test_grid(blocks):
    partial, combine = lower_core(V4, blocks, 98304)
    assert partial["KTOKENS"] == 384
    assert partial["ETOKENS"] == 1152
    assert combine["PLAN"].blocks == blocks
    assert combine["PLAN"].one_row and combine["PLAN"].one_vector


@pytest.mark.parametrize("problem,blocks,capacity", [
    (V4, 107, 98304), (V4, 108, 98288),
    (CoreProblem(0, 74752, 18, 37376), 128, 98304),
    (CoreProblem(3, 74753, 18, 37376), 128, 98304),
    (CoreProblem(3, 74752, 18, 37360), 128, 98304),
    (CoreProblem(3, 74752, 65536, 37376), 128, 98304),
])
def test_invalid_geometry(problem, blocks, capacity):
    with pytest.raises(ValueError):
        lower_core(problem, blocks, capacity)


def test_late_reserves_six_producer_blocks():
    from aic.core.codegen.nvgpu.sm100.hca.lowering import lower_late_core

    with pytest.raises(ValueError, match="late tile"):
        lower_late_core(V4, 123, 98304, 128)
    partial, combine = lower_late_core(V4, 122, 98304, 128)
    assert partial["TPR"] == combine["TPR"] == 6
    assert partial["C_RATIO"] == combine["C_RATIO"] == 128


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("regions", [False, True])
def test_core_effects(late, regions):
    from mlir import ir
    from aic.core.dialects.compute import register_dialect
    from aic.targets.nvgpu.common.hca_core import match_core
    from aic.importer.hca.core import import_core
    from aic.core.errors import PolyUnsupported

    opts = dict(rank=1, late=late, regions=regions)
    source = import_core(V4, 65536, 108, **opts)
    assert match_core(source, **opts) == (V4, 108)
    for wrong in (dict(rank=2), dict(late=not late), dict(regions=not regions)):
        with pytest.raises(PolyUnsupported):
            match_core(source, **(opts | wrong))
    stores = [line for line in source.splitlines() if "materialize_in_destination" in line]
    assert len(stores) == (6 if late else 7)
    value = stores[0].split()[1]
    consumer = f"    %unused = arith.addf {value}, {value} : tensor<6x64x512xbf16>"
    increment = 216 if late else 108
    changes = [source.replace(store, "") for store in stores]
    changes.extend([source.replace(stores[0], consumer + "\n" + stores[0]),
                    source.replace("constant 1048576 :", "constant 524288 :"),
                    source.replace(f"constant {increment} : i64", "constant 1 : i64"),
                    source.replace("constant -32768 : i16", "constant 0 : i16"),
                    source.replace("arith.divf", "arith.mulf")])
    for bad in changes:
        assert bad != source
        with ir.Context() as ctx:
            if regions:
                register_dialect(ctx)
            ir.Module.parse(bad)
        with pytest.raises(PolyUnsupported):
            match_core(bad, **opts)


def test_core_residency():
    from aic.sched.nvgpu.sm100.hca.core import core_schedule
    from aic.core.codegen.nvgpu.sm100.hca.lowering import lower_persistent

    for late in (True, False):
        sms = 108 + 6 * late
        producers = core_schedule(late)
        _, _, grid = lower_persistent(V4, 108, 98304, sms, late, producers)
        assert grid == ((6, 1, 1) if late else None)
        with pytest.raises(ValueError):
            lower_persistent(V4, 108, 98304, sms - 1, late, producers)
        with pytest.raises(ValueError):
            lower_persistent(V4, 108, 98304, sms, late, core_schedule(not late))


def test_persistent_import_rejects_flash_layout():
    from aic.problems.hca.core import FLASH_LAYOUT
    from aic.importer.hca.core import import_core

    p = CoreProblem(3, 149760, 546, 1728, FLASH_LAYOUT)
    with pytest.raises(ValueError, match="persistent"):
        import_core(p, 65536, 108, 1, late=False, regions=True)
