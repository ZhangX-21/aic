import pytest

from aic.core.codegen.nvgpu.sm100.mhc.tail import gen_hc_tail, gen_hc_tail_kernel
from aic.problems.mhc.tail import HcTailProblem
from aic.core.errors import PolyUnsupported
from aic.core.codegen.nvgpu.sm100.mhc.lowering import lower_hc_tail


@pytest.mark.parametrize("variant", [
    {"sqrt": "typo"}, {"div": "typo"}, {"unknown": True}, {"sigmoid_ex2": False}, {"sigmoid_ex2": 1}, [],
])
def test_tail_math_rejected_before_builder(monkeypatch, variant):
    monkeypatch.setattr("aic.core.codegen.nvgpu.sm100.mhc.tail.KernelBuilder",
                        lambda *args: pytest.fail("built kernel"))
    with pytest.raises(PolyUnsupported):
        gen_hc_tail(1, 256, variant=variant)
    with pytest.raises(PolyUnsupported):
        gen_hc_tail_kernel(256, variant=variant)


def test_tail_math_options():
    default = gen_hc_tail_kernel(256)
    assert default == gen_hc_tail(1, 256, variant=dict(sqrt="approx", div="full", sigmoid_ex2=True))[1]
    assert "nvvm.sqrt.approx" in default and "full = true" in default
    rn = gen_hc_tail_kernel(256, variant=dict(sqrt="rn", div="rn"))
    assert "nvvm.sqrt " in rn and "nvvm.sqrt.approx" not in rn and "full = true" not in rn
    with pytest.raises(PolyUnsupported, match="separate sqrt"):
        gen_hc_tail(1, 256, aux=False, mhc=True, variant=dict(sqrt="rn"))


@pytest.mark.parametrize("m,h", [(0, 256), (17, 256), (1, 0), (1, -256), (1, 4095), (1, 8448)])
def test_invalid(m, h):
    with pytest.raises(PolyUnsupported):
        gen_hc_tail(m, h)


@pytest.mark.parametrize("h", [256, 4096, 4352, 8192])
def test_layout(h):
    plan = lower_hc_tail(HcTailProblem(16, h, True))
    _, text, grid, block, smem = gen_hc_tail(16, h)
    assert grid == (16, 1, 1) and block == (h // 8, 1, 1)
    assert text.count("griddepcontrol") == 2
    if h == 256:
        assert smem == 0
    else:
        assert 20 <= plan.rms_offset <= 28
        assert smem == 32 * (h // 256)
    assert "griddepcontrol" not in gen_hc_tail(1, h, aux=False, pdl=False)[1]


@pytest.mark.parametrize("regions", [True, False])
@pytest.mark.parametrize("aux", [True, False])
@pytest.mark.parametrize("m,h", [(1, 256), (6, 4096), (16, 8192)])
def test_tail_dataflow(regions, aux, m, h):
    from dataclasses import replace

    from aic.targets.nvgpu.linalg import read_linalg
    from aic.targets.nvgpu.common.contracts import match_tail
    from aic.importer.mhc.tail import import_tail

    p = HcTailProblem(m, h, aux, 2e-5, 1e-5, 3e-6)
    source = import_tail(p, regions=regions)
    prog = read_linalg(source)
    assert match_tail(prog, p) == p
    for change in (dict(aux=not aux), dict(norm_eps=1e-6), dict(hc_eps=1e-6), dict(rms_eps=1e-6)):
        with pytest.raises(PolyUnsupported):
            match_tail(prog, replace(p, **change))
    assert "math.sqrt" in source
    with pytest.raises(PolyUnsupported):
        match_tail(read_linalg(source.replace("math.sqrt", "math.rsqrt")), p)
    prog.stmts.append(prog.stmts[-1])
    with pytest.raises(PolyUnsupported):
        match_tail(prog, p)


@pytest.mark.parametrize("regions", [False, True])
def test_tail_rejects_masked_fastmath(regions):
    import re

    from aic.targets.nvgpu.linalg import read_linalg
    from aic.targets.nvgpu.common.contracts import match_tail
    from aic.importer.mhc.tail import import_tail

    p = HcTailProblem(6, 4096, False)
    source = import_tail(p, regions=regions)
    source, count = re.subn(r"(math\.exp2 %\w+) : f32",
                            r"\1 fastmath<fast> {test.other = #arith.fastmath<none>} : f32", source)
    assert count == 1
    prog = read_linalg(source)
    with pytest.raises(PolyUnsupported):
        match_tail(prog, p)


@pytest.mark.parametrize("regions", [False, True])
@pytest.mark.parametrize("aux", [False, True])
def test_local_binding_imports_once(monkeypatch, regions, aux):
    from aic.targets.nvgpu.sm100 import hc_tail as backend
    from aic.module.mhc.hc_tail import compile_tail

    monkeypatch.setenv("AIC_COMPUTE_REGIONS", str(int(regions)))
    monkeypatch.setattr("torch.cuda.is_current_stream_capturing", lambda: False)
    imports = []
    original = backend.import_tail

    def record(problem, *, regions):
        imports.append((problem, regions))
        return original(problem, regions=regions)

    monkeypatch.setattr(backend, "import_tail", record)
    monkeypatch.setattr(backend, "match_tail", lambda *a: pytest.fail("re-matched a local import"))
    monkeypatch.setattr(backend, "HcTail", lambda m, h, aux, pdl, **eps: (HcTailProblem(m, h, aux, **eps), pdl))
    p = HcTailProblem(3, 512, aux, 0.12, 0.03, 0.02)
    result = compile_tail(p.M, p.H, aux, pdl=False, norm_eps=p.norm_eps, hc_eps=p.hc_eps, rms_eps=p.rms_eps)
    assert result == (p, False)
    assert imports == [(p, regions)]


@pytest.mark.parametrize("change", ["map", "view", "detached", "outputs", "stale", "eps_attr", "variant"])
def test_tail_rejects_edited_program(change):
    from copy import copy
    from dataclasses import replace

    from aic.targets.nvgpu.linalg import read_linalg
    from aic.targets.nvgpu.common.contracts import match_tail
    from aic.importer.mhc.tail import import_tail

    p = HcTailProblem(2, 256, True)
    prog = read_linalg(import_tail(p, regions=True))
    group, = prog.groups
    assert group.attr("eps_outside_sqrt") == "true"
    arg = prog.stmts[0].ins[0]
    if change == "map":
        arg.dims.reverse()
    elif change == "view":
        arg.array.view = (prog.arrays[1], [0, 0])
    elif change == "detached":
        arg.array = copy(arg.array)
    elif change == "outputs":
        prog.groups[0] = replace(group, outputs=group.outputs[::-1])
    elif change == "stale":
        prog.stmts[0] = copy(prog.stmts[0])
    elif change == "eps_attr":
        prog.groups[0] = replace(group, attrs=tuple((k, "0.25" if k == "hc_eps" else v) for k, v in group.attrs))
    else:
        p = replace(p, mhc=True)
    with pytest.raises(PolyUnsupported):
        match_tail(prog, p)
