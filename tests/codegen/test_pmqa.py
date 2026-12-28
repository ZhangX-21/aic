import pytest

from aic.problems.mla.pmqa import PmqaProblem
from aic.core.codegen.nvgpu.sm100.mla.pmqa_lowering import lower_pmqa


@pytest.mark.parametrize("n,w", [(1, 64), (6, 4096), (32, 131072), (1, 131392)])
def test_coverage(n, w):
    p = lower_pmqa(PmqaProblem(n, w, 0, w), 152, 2, 4)
    assert p.grid[0] * p.tiles * 128 >= w
    assert p.grid[1] == n and p.tiles <= 4


@pytest.mark.parametrize("rows,stride,occ", [(0, 64, 1), (1, 63, 1), (1, 64, 0)])
def test_invalid(rows, stride, occ):
    with pytest.raises(ValueError):
        lower_pmqa(PmqaProblem(rows, 64, 1, stride), 152, occ, 4)


def test_auto_respects_device_and_explicit_occupancy():
    p = PmqaProblem(8, 4096, 64, 4096)
    assert lower_pmqa(p, 152, None, 4).ctas == 19
    assert lower_pmqa(p, 152, 2, 4).ctas == 32
    assert lower_pmqa(p, 144, None, 4).ctas == 32


@pytest.mark.parametrize("n,w,stride", [(33, 64, 1), (1, 2**20 + 1, 1), (2, 64, 2**30)])
def test_index_limits(n, w, stride):
    with pytest.raises(ValueError):
        lower_pmqa(PmqaProblem(n, w, stride, w), 152, None, 4)


@pytest.mark.parametrize("rows,width", [(1, 131072), (6, 131392), (32, 4096)])
def test_persistent_slots(rows, width):
    p = PmqaProblem(rows, width, 0, width)
    plan = lower_pmqa(p, 152, None, 4)
    assert plan.persistent and plan.tiles == 4
    assert plan.block == (192, 1, 1)
    assert plan.grid == (plan.ctas, rows, 1)
    first = plan.weights + 64 * 4
    assert plan.barriers == (first, first + 32, first + 64)
    assert first + 96 <= plan.smem
    for sms, occupancy, stages in ((144, None, 4), (152, 2, 4), (152, None, 3)):
        assert not lower_pmqa(p, sms, occupancy, stages).persistent


@pytest.mark.parametrize("regions", [False, True])
@pytest.mark.parametrize("n,stride", [(1, 64), (6, 0), (6, 68), (32, 64)])
def test_pmqa_graph(regions, n, stride):
    import torch
    from aic.targets.nvgpu.linalg import read_linalg
    from aic.targets.nvgpu.common.contracts import verify_pmqa
    from aic.importer.mla.pmqa import import_pmqa
    from aic.core.errors import PolyUnsupported

    with torch.device("meta"):
        args = (torch.empty(n, 1, 64, 128, dtype=torch.float8_e4m3fn),
                torch.empty(80, 64, 1, 132, dtype=torch.uint8), torch.empty(n, 64),
                torch.empty(n, dtype=torch.int32), torch.empty_strided((n, 64), (stride, 1), dtype=torch.int32),
                torch.empty(n, 4096))
    problem = PmqaProblem(n, 4096, stride, 4096)
    source = import_pmqa(args, regions=regions)
    prog = read_linalg(source)
    verify_pmqa(prog, problem)
    for change in (lambda p: p.stmts.append(p.stmts[-1]),
                   lambda p: setattr(p.stmts[0], "captures", p.stmts[0].captures[::-1]),
                   lambda p: p.stmts[-1].body[-1][2].reverse(),
                   lambda p: p.stmts[0].index_axes.clear(),
                   lambda p: p.stmts[3].ins[1].dims.reverse(),
                   lambda p: p.stmts[5].nondefault_arith.add(p.stmts[5].body[-1][0])):
        malformed = read_linalg(source)
        change(malformed)
        with pytest.raises(PolyUnsupported):
            verify_pmqa(malformed, problem)
    with pytest.raises(PolyUnsupported):
        verify_pmqa(read_linalg(source.replace("8192", "8191")), problem)


@pytest.mark.parametrize("n", [1, 6])
def test_one_column(n):
    import torch
    from aic.targets.nvgpu.linalg import read_linalg
    from aic.targets.nvgpu.common.contracts import verify_pmqa
    from aic.importer.mla.pmqa import import_pmqa

    with torch.device("meta"):
        args = (torch.empty(n, 1, 64, 128, dtype=torch.float8_e4m3fn),
                torch.empty(1, 64, 1, 132, dtype=torch.uint8), torch.empty(n, 64),
                torch.empty(n, dtype=torch.int32), torch.empty(n, 1, dtype=torch.int32), torch.empty(n, 1))
    verify_pmqa(read_linalg(import_pmqa(args, regions=True)), PmqaProblem(n, 1, 1, 1))


def test_tma_coordinate_overflow():
    from aic.module.mla.pmqa import _maps

    with pytest.raises(ValueError, match="coordinate"):
        _maps(0, 0, 1, 2**31 // 66 + 1)


@pytest.mark.parametrize("width,unroll", [(38911, True), (38912, True), (38913, False)])
def test_pmqa_ring_trip_count(width, unroll):
    plan = lower_pmqa(PmqaProblem(4, width, (width + 63) // 64, width), 152, None, 4)
    assert plan.persistent and plan.ctas == 76
    assert plan.unroll_producer == unroll


@pytest.mark.parametrize("regions", [False, True])
def test_pmqa_scalar_metadata(regions):
    import re

    import torch
    from aic.targets.nvgpu.linalg import read_linalg
    from aic.targets.nvgpu.common.contracts import verify_pmqa
    from aic.importer.mla.pmqa import import_pmqa
    from aic.core.errors import PolyUnsupported

    with torch.device("meta"):
        args = (torch.empty(6, 1, 64, 128, dtype=torch.float8_e4m3fn),
                torch.empty(80, 64, 1, 132, dtype=torch.uint8), torch.empty(6, 64),
                torch.empty(6, dtype=torch.int32), torch.empty(6, 64, dtype=torch.int32), torch.empty(6, 4096))
    problem = PmqaProblem(6, 4096, 64, 4096)
    source = import_pmqa(args, regions=regions)
    annotated, count = re.subn(r"(arith\.(?:cmpi|bitcast) [^:\n]+) :", r'\1 {test.note = "ok"} :', source)
    assert count == 4
    verify_pmqa(read_linalg(annotated), problem)
    wrong_type = annotated.replace("i8 to f8E4M3FN", "i8 to f8E5M2", 1).replace("f8E4M3FN to f32", "f8E5M2 to f32", 1)
    for text in (annotated.replace("cmpi slt", "cmpi sle", 1), wrong_type):
        program = read_linalg(text)
        with pytest.raises(PolyUnsupported):
            verify_pmqa(program, problem)
    program = read_linalg(annotated)
    program.stmts[-1].bitcast_types.clear()
    with pytest.raises(PolyUnsupported):
        verify_pmqa(program, problem)
