import pytest

from aic.problems.hca.core import CoreProblem
from aic.core.codegen.nvgpu.sm100.hca.lowering import lower_partial


@pytest.mark.parametrize("version,serial", [("3.7.1+local", True), ("3.8.0", False)])
def test_partial_order(version, serial):
    cfg = lower_partial(CoreProblem(3, 74752, 18, 37376), gluon_version=version)
    assert cfg["SERIAL_Q"] is serial
    assert (cfg["KT"], cfg["NT"], cfg["KTOKENS"], cfg["ETOKENS"]) == (2, 18, 384, 1152)


@pytest.mark.parametrize("stride", [0, 37360, 37377, 1 << 30])
def test_partial_invalid_stride(stride):
    with pytest.raises(ValueError):
        lower_partial(CoreProblem(3, 74752, 18, stride))


@pytest.mark.parametrize("mode", [0, 1, 2])
@pytest.mark.parametrize("regions", [False, True])
def test_partial_dataflow(mode, regions):
    from aic.targets.nvgpu.common.hca_partial import match_partial
    from aic.importer.hca.partial import import_partial
    from aic.core.errors import PolyUnsupported

    p = CoreProblem(3, 74752, 18, 37376)
    src = import_partial(p, mode, 55007, regions=regions)
    assert match_partial(src, mode, regions=regions) == p
    with pytest.raises(PolyUnsupported):
        match_partial(src, (mode + 1) % 3, regions=regions)
    stores = [line for line in src.splitlines() if "materialize_in_destination" in line]
    assert len(stores) == (4 if mode == 2 else 3)
    mx, total = [line.split()[1] for line in stores[1:3]]
    changes = [src.replace(stores[-1], ""), src.replace(stores[0], (stores[0] + "\n") * 2),
               src.replace(stores[1], stores[1].replace(mx, total)),
               src.replace("0x3FB8AA3B", "0x3F800000"), src.replace("math.exp2", "math.exp")]
    if mode == 2:
        changes.append(src.replace("arith.constant 20 : i32", "arith.constant 19 : i32"))
    for changed in changes:
        assert changed != src
        with pytest.raises(PolyUnsupported):
            match_partial(changed, mode, regions=regions)


def test_partial_tile_ownership():
    from aic.sched.nvgpu.sm100.hca.core import partial_schedule
    from aic.core.codegen.nvgpu.sm100.hca.lowering import lower_standalone

    p = CoreProblem(3, 74752, 18, 37376)
    for mode in range(3):
        cfg, grid = lower_standalone(p, mode, partial_schedule(mode, gluon_version="3.7.1"))
        assert cfg["SERIAL_Q"] and cfg["STANDALONE"]
        assert bool(cfg.get("TILE1")) == (mode == 1)
        assert grid == (6, 1 if mode == 2 else 18, 1)
    with pytest.raises(ValueError):
        lower_standalone(p, 1, partial_schedule(2))
    with pytest.raises(ValueError):
        partial_schedule(3)


@pytest.mark.parametrize("mode", [0, 1])
@pytest.mark.parametrize("regions", [False, True])
def test_flash_partial(mode, regions):
    from aic.problems.hca.core import FLASH_LAYOUT
    from aic.targets.nvgpu.common.hca_partial import match_partial
    from aic.importer.hca.partial import import_partial
    from aic.core.errors import PolyUnsupported
    from aic.core.codegen.nvgpu.sm100.hca.lowering import lower_standalone
    from aic.sched.nvgpu.sm100.hca.core import partial_schedule

    p = CoreProblem(5828, 149760, 58407, 1728, FLASH_LAYOUT)
    src = import_partial(p, mode, 131072, regions=regions)
    assert match_partial(src, mode, regions=regions) == p
    cfg, grid = lower_standalone(p, mode, partial_schedule(mode, tiles=p.tiles))
    assert (cfg["NT"], cfg["EIS"], cfg["KP_SHIFT"], cfg["EP_SHIFT"]) == (19, 1088, 8, 1)
    assert (cfg["KP_SCALE_OFF"], cfg["EP_SCALE_OFF"]) == (256 * 576, 2 * 576)
    assert grid == (6, 19, 1)
    assert cfg["PIPELINE_FIRST"] == (mode == 1)
    for changed in (src.replace("6x1088xi32", "6x1024xi32"), src.replace("math.exp2", "math.exp")):
        assert changed != src
        with pytest.raises(PolyUnsupported):
            match_partial(changed, mode, regions=regions)


def test_flash_rejects_incompatible_layouts():
    from aic.problems.hca.core import FLASH_LAYOUT
    from aic.core.codegen.nvgpu.sm100.hca.lowering import lower_core

    with pytest.raises(ValueError):
        CoreProblem(3, 149760, 546, 1728, (256, 2, 1024))
    with pytest.raises(ValueError):
        lower_partial(CoreProblem(3, 74752, 546, 1728, FLASH_LAYOUT))
    with pytest.raises(ValueError):
        lower_core(CoreProblem(3, 149760, 546, 1728, FLASH_LAYOUT), 128, 1 << 20)


@pytest.mark.parametrize("regions", [False, True])
def test_flash_late_requires_ready_metadata(regions):
    from aic.targets.nvgpu.common.hca_partial import match_partial
    from aic.core.codegen.nvgpu.sm100.hca.core import gen_late_tile
    from aic.problems.hca.core import FLASH_LAYOUT
    from aic.importer.hca.partial import import_partial
    from aic.core.codegen.nvgpu.sm100.hca.lowering import lower_standalone
    from aic.sched.nvgpu.sm100.hca.core import partial_schedule

    p = CoreProblem(3, 149760, 546, 1728, FLASH_LAYOUT)
    src = import_partial(p, 2, 65536, regions=regions)
    assert match_partial(src, 2, regions=regions) == p
    schedule = partial_schedule(2, tiles=19, metadata_ready=True)
    cfg, grid = lower_standalone(p, 2, schedule, metadata_ready=True)
    assert cfg["READY_LATE"] and grid == (6, 1, 1)
    _, text = gen_late_tile(cfg)
    prefix, active = text.split("nvvm.griddepcontrol wait")
    assert "scf.if" in prefix and prefix.count("llvm.load") == 2
    assert "llvm.store" not in prefix and "atomicrmw" not in prefix
    assert active.index("llvm.load") < active.index("griddepcontrol launch_dependents")
    assert active.index("griddepcontrol launch_dependents") < active.index("atomicrmw")
    with pytest.raises(ValueError, match="Flash late"):
        partial_schedule(2, tiles=19)
    with pytest.raises(ValueError, match="Flash late"):
        lower_standalone(p, 2, partial_schedule(2))
