from dataclasses import replace

import pytest

from aic.problems.mla.core import MlaCoreProblem
from aic.core.codegen.nvgpu.sm100.mla.core_lowering import lower_core, lower_partial


BASE = MlaCoreProblem(6, 20000, 2048, 128, 0.044)


def test_grid():
    assert lower_core(BASE).blocks is None
    assert lower_core(BASE, 296).blocks == 204
    assert lower_core(BASE, 8).blocks == 8
    assert lower_core(BASE).tiles == 34
    assert lower_core(replace(BASE, window=1)).tiles == 33
    assert lower_core(replace(BASE, window=2048)).tiles == 64


@pytest.mark.parametrize("changes", [
    dict(batch=0), dict(batch=9), dict(rows=0), dict(topk=1984, window=64),
    dict(topk=0), dict(window=2049), dict(scale=float("nan")), dict(scale=0.0),
])
def test_bad_geometry(changes):
    with pytest.raises(ValueError):
        lower_core(replace(BASE, **changes))


@pytest.mark.parametrize("blocks", [False, 0, 297])
def test_bad_budget(blocks):
    with pytest.raises(ValueError):
        lower_core(BASE, blocks)


def test_partial_geometry():
    assert lower_partial(replace(BASE, topk=1, window=1)).tiles == 2
    uneven = lower_partial(replace(BASE, topk=1000, window=100))
    assert (uneven.top_tiles, uneven.tiles) == (16, 18)
    assert lower_partial(BASE) == lower_core(BASE)


@pytest.mark.parametrize("changes", [
    dict(batch=True), dict(rows=2**31), dict(window=2049), dict(topk=0), dict(scale=float("inf")),
])
def test_bad_partial_geometry(changes):
    with pytest.raises(ValueError):
        lower_partial(replace(BASE, **changes))


@pytest.mark.parametrize("regions", [False, True])
@pytest.mark.parametrize("core", [False, True])
@pytest.mark.parametrize("problem", [
    BASE, MlaCoreProblem(1, 1, 2047, 1, 1.0), MlaCoreProblem(8, 4000, 2048, 2048, 0.0625),
])
def test_verify_attention(problem, core, regions):
    from aic.targets.nvgpu.linalg import read_linalg
    from aic.importer.mla.partial import import_mla_partial
    from aic.targets.nvgpu.common.contracts import verify_partial
    from aic.core.errors import PolyUnsupported

    prog = read_linalg(import_mla_partial(problem, core=core, regions=regions))
    verify_partial(prog, problem, core=core)
    with pytest.raises(PolyUnsupported):
        verify_partial(prog, replace(problem, scale=0.125), core=core)
    for j, attr, bad in [(0, "integer_predicates", {}), (1, "bitcast_types", {}),
                         (2, "index_axes", {}), (6, "nondefault_arith", {"fast"}),
                         (9, "float_predicates", {}), (14, "body", []),
                         (17, "out_read", False), (-1, "yield_name", "wrong")]:
        st = prog.stmts[j]
        old = getattr(st, attr)
        setattr(st, attr, bad)
        with pytest.raises(PolyUnsupported):
            verify_partial(prog, problem, core=core)
        setattr(st, attr, old)
    prog.stmts.append(prog.stmts[-1])
    with pytest.raises(PolyUnsupported):
        verify_partial(prog, problem, core=core)


def test_single_index_each():
    from aic.targets.nvgpu.linalg import read_linalg
    from aic.importer.mla.partial import import_mla_partial
    from aic.targets.nvgpu.common.contracts import verify_partial

    p = replace(BASE, topk=1, window=1)
    verify_partial(read_linalg(import_mla_partial(p, core=False, regions=True)), p, core=False)


@pytest.mark.parametrize("tiles", [33, 34, 48, 49, 50, 64])
def test_paired_reduction_requires_every_partial_to_have_a_block(tiles):
    problem = replace(BASE, window=(tiles - 32) * 64)
    count = problem.batch * tiles
    assert lower_core(problem, 296).paired_reduce == (count <= 296)
    assert not lower_core(problem, min(count - 1, 296)).paired_reduce
    assert not lower_core(problem).paired_reduce
    assert lower_core(problem).full_index_tiles
    assert not lower_core(replace(problem, window=problem.window - 1)).full_index_tiles
    assert not lower_core(replace(problem, topk=2047)).full_index_tiles


@pytest.mark.parametrize("core", [True, False])
def test_invalid_reduction_before_schedule(monkeypatch, core):
    from aic.targets.nvgpu.sm100 import mla_core
    from aic.targets.nvgpu.linalg import read_linalg
    from aic.importer.mla.partial import import_mla_partial
    from aic.core.errors import PolyUnsupported

    prog = read_linalg(import_mla_partial(BASE, core=core, regions=True))
    prog.stmts[17].out_read = False
    monkeypatch.setattr(mla_core, "lower_core" if core else "lower_partial",
                        lambda *args: pytest.fail("premature schedule"))
    with pytest.raises(PolyUnsupported):
        if core:
            mla_core.bind_core(program=prog, problem=BASE, blocks=None)
        else:
            mla_core.bind_partial(program=prog, problem=BASE)


def test_split_core_reuses_partial_binding(monkeypatch):
    from aic.module.mla import mla_core

    calls = []
    monkeypatch.setattr(mla_core, "read_linalg", lambda source: source)
    monkeypatch.setattr(mla_core, "import_mla_partial", lambda p, *, core, regions: core)

    def bind(kind, **options):
        calls.append((kind, options["program"], options.get("blocks")))
        return object()

    monkeypatch.setattr(mla_core.implementations, "bind", bind)
    mla_core._bind(BASE)
    mla_core._bind(BASE, blocks=8)
    assert calls == [("mla_partial", False, None), ("mla_core", True, 8)]
