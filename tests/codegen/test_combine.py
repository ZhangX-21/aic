import pytest


def test_combine():
    from aic.problems.hca.combine import HcaCombineProblem
    from aic.core.codegen.nvgpu.sm100.hca.lowering import lower_combine

    p = HcaCombineProblem(6, 18, 4, 6, 128)
    for n in (47, 48, 95, 96, 152):
        plan = lower_combine(p, n, 98304)
        assert plan.one_row == (n >= 96)
        assert plan.one_vector == (n >= 48)
    with pytest.raises(ValueError):
        lower_combine(p, 152, 98288)
    assert lower_combine(p, 152, 98304, gluon_version="3.7.1").serial
    assert not lower_combine(p, 152, 98304, gluon_version="3.8.0").serial


@pytest.mark.parametrize("tokens, tiles, ranks, blocks, capacity", [
    (0, 18, 4, 128, 98304), (6, 33, 4, 128, 98304), (6, 18, 2, 128, 98304),
    (6, 18, 4, 0, 98304), (6, 18, 4, 128, 98305),
])
def test_reject_geometry(tokens, tiles, ranks, blocks, capacity):
    from aic.problems.hca.combine import HcaCombineProblem
    from aic.core.codegen.nvgpu.sm100.hca.lowering import lower_combine

    with pytest.raises(ValueError):
        lower_combine(HcaCombineProblem(tokens, tiles, ranks, 6, 128), blocks, capacity)


@pytest.mark.parametrize("regions", [False, True])
@pytest.mark.parametrize("tokens,tiles", [(1, 1), (6, 18), (16, 32)])
def test_local_combine(regions, tokens, tiles):
    from aic.targets.nvgpu.linalg import read_linalg
    from aic.targets.nvgpu.common.contracts import match_combine
    from aic.importer.attention import import_combine
    from aic.core.errors import PolyUnsupported

    text = import_combine(tokens, tiles, regions=regions)
    program = read_linalg(text)
    p = match_combine(program, 4, 6, 128)
    assert (p.tokens, p.tiles) == (tokens, tiles)
    program.stmts.append(program.stmts[-1])
    with pytest.raises(PolyUnsupported):
        match_combine(program, 4, 6, 128)
    for old, new in (("arith.cmpf ogt", "arith.cmpf oge"), ("arith.maxnumf", "arith.maximumf"),
                     ("math.exp2", "math.exp")):
        assert old in text
        changed = read_linalg(text.replace(old, new, 1))
        with pytest.raises(PolyUnsupported):
            match_combine(changed, 4, 6, 128)


@pytest.mark.parametrize("specialize", [True, False])
def test_combine_launch_contract(monkeypatch, specialize):
    from aic.core.implementations import implementations
    from aic.targets.nvgpu.linalg import read_linalg
    from aic.targets.nvgpu.sm100.hca import combine_binding as binding
    from aic.importer.attention import import_combine

    monkeypatch.setattr(binding, "load_kernels", lambda text: text)
    monkeypatch.setattr(binding, "Launcher", lambda *args, **kw: (args, kw))
    opts = dict(backend="nvgpu", route="kernel", exact=True, ranks=4, tpr=6, ratio=128,
                program=read_linalg(import_combine(6, 18, regions=True)), blocks=152,
                slot_bytes=1 << 20, specialize=specialize)
    with pytest.raises(ValueError, match="rank"):
        implementations.bind("hca_combine", rank=4, **opts)
    args, kw = implementations.bind("hca_combine", rank=2, **opts)
    assert args[1:] == ("hca_combine", (152, 1, 1), (128, 1, 1), 0, 14)
    assert kw == dict(scalars=(2, 1 << 20), pdl=True)
    assert "ld.relaxed.sys" in args[0] and "st.relaxed.sys" in args[0]
