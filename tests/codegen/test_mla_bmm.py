import pytest

from aic.core.codegen.nvgpu.sm100.mla.bmm import emit_bmm
from aic.problems.mla.bmm import MlaBmmProblem
from aic.core.codegen.nvgpu.sm100.mla.bmm_lowering import lower_kc, lower_vc


@pytest.mark.parametrize("nc", [32, 64])
@pytest.mark.parametrize("stride", [192, 256])
def test_kc_tile(nc, stride):
    plan = lower_kc(MlaBmmProblem(6, 16, 192, 512, stride), nc)
    assert plan.grid == (512 // nc, 16, 1)
    assert plan.block == (nc * 2, 1, 1)
    assert plan.smem == (nc * 2 + 16) * 192
    name, text = emit_bmm(plan)
    assert name == "mla_bmm_kc"
    assert text.count("nvvm.mma.sync") == 12


@pytest.mark.parametrize("t,h,k,n,stride,nc", [
    (0, 16, 192, 512, 192, 64), (9, 16, 192, 512, 256, 64),
    (6, 8, 192, 512, 192, 64), (6, 16, 128, 512, 192, 64),
    (6, 16, 192, 256, 192, 64), (6, 16, 192, 512, 193, 64),
    (6, 16, 192, 512, 192, 16),
])
def test_invalid_kc(t, h, k, n, stride, nc):
    with pytest.raises(ValueError):
        lower_kc(MlaBmmProblem(t, h, k, n, stride), nc)


@pytest.mark.parametrize("nc", [32, 64])
@pytest.mark.parametrize("tokens", [1, 6, 8])
def test_vc_tile(nc, tokens):
    plan = lower_vc(MlaBmmProblem(tokens, 16, 512, 256, 512), nc)
    assert plan.grid == (256 // nc, 16, 1)
    assert plan.output_stride == (tokens * 256, 256, 1)
    assert plan.smem == (nc * 2 + 16) * 512
    assert 512 % plan.chunk == 0 and 512 // plan.chunk <= 8
    _, text = emit_bmm(plan, "mla_bmm_vc")
    assert text.count("nvvm.mma.sync") == 32


@pytest.mark.parametrize("shape", [
    (0, 16, 512, 256, 512), (9, 16, 512, 256, 512),
    (6, 16, 512, 256, 516), (6, 16, 192, 512, 256),
])
def test_invalid_vc(shape):
    with pytest.raises(ValueError):
        lower_vc(MlaBmmProblem(*shape))


@pytest.mark.parametrize("tokens", [1, 7, 8, 9])
def test_vc_contraction(tokens):
    from aic.targets.nvgpu.linalg import read_linalg
    from aic.targets.nvgpu.common.contracts import match_bmm
    from aic.importer.mla.bmm import import_projection
    from aic.core.errors import PolyUnsupported

    p = MlaBmmProblem(tokens, 16, 512, 256, 512)
    stride = (tokens * 256, 256, 1)
    prog = read_linalg(import_projection(p, stride), fuse_special=True, chip="sm_100a")
    assert match_bmm(prog) == (p, stride)
    fill, dot, store = prog.stmts
    for obj, key, value in (
        (prog, "groups", []), (prog, "copies", [None]), (prog, "func_args", prog.func_args[::-1]),
        (fill, "yield_name", fill.out_arg), (dot.ins[0], "dims", [0, 1, 3]),
        (dot.ins[1], "dims", [0, 2, 3]), (dot, "out_read", False),
        (dot, "body", dot.body[::-1]), (dot, "yield_name", dot.out_arg),
        (store, "yield_name", store.out_arg), (store.ins[0], "array", dot.ins[0].array),
    ):
        old = getattr(obj, key)
        setattr(obj, key, value)
        with pytest.raises(PolyUnsupported):
            match_bmm(prog)
        setattr(obj, key, old)
    if tokens > 8:
        with pytest.raises(ValueError):
            lower_vc(p)
    else:
        _, text = emit_bmm(lower_vc(p, direct_x=True), "mla_bmm_vc")
        assert text.index("griddepcontrol wait") < text.index("nvvm.cp.async")
        assert text.rindex("llvm.store") < text.index("griddepcontrol launch_dependents")


@pytest.mark.parametrize("tokens", [1, 7, 8])
@pytest.mark.parametrize("nc", [32, 64])
def test_vc_staging(tokens, nc):
    p = MlaBmmProblem(tokens, 16, 512, 256, 512)
    base = lower_vc(p, nc)
    direct = lower_vc(p, nc, direct_x=True)
    assert not base.x_pitch and not direct.x_pitch
    plan = lower_vc(p, nc, direct_x=True, aligned_x=True)
    assert plan.x_pitch == (1040 if nc == 32 else 0)
    assert plan.smem == base.smem + tokens * plan.x_pitch
    _, text = emit_bmm(plan, "mla_bmm_vc")
    copies = p.k // 16 + (tokens if nc == 32 else 0)
    assert text.count("nvvm.cp.async.shared.global") == copies
    assert text.index("griddepcontrol wait") < text.index("nvvm.cp.async")
    assert text.rindex("llvm.store") < text.index("griddepcontrol launch_dependents")


@pytest.mark.parametrize("nc", [32, 64])
@pytest.mark.parametrize("tokens", [1, 4, 5, 7, 8])
@pytest.mark.parametrize("stride", [192, 256])
def test_kc_contraction(nc, tokens, stride):
    from aic.targets.nvgpu.linalg import read_linalg
    from aic.targets.nvgpu.common.contracts import match_bmm
    from aic.importer.mla.bmm import import_projection

    p = MlaBmmProblem(tokens, 16, 192, 512, stride)
    layout = (512, 8192, 1)
    prog = read_linalg(import_projection(p, layout), fuse_special=True, chip="sm_100a")
    assert match_bmm(prog) == (p, layout)
    direct = lower_kc(p, nc, direct_x=True)
    assert not direct.x_pitch and not direct.matrix_x
    plan = lower_kc(p, nc, direct_x=True, aligned_x=True)
    assert plan.matrix_x and plan.x_pitch == 400
    assert plan.smem == direct.smem + tokens * plan.x_pitch
    _, text = emit_bmm(plan)
    assert text.count("nvvm.ldmatrix") == 24
    assert text.count("nvvm.mma.sync") == 12
    assert text.index("griddepcontrol wait") < text.index("nvvm.cp.async")
    assert text.index("nvvm.cp.async.wait.group") < text.index("nvvm.ldmatrix")
    assert text.rindex("llvm.store") < text.index("griddepcontrol launch_dependents")


def test_kc_rejects_head_major_output():
    from aic.targets.nvgpu.linalg import read_linalg
    from aic.targets.nvgpu.sm100.mla.projection import bind_kc
    from aic.importer.mla.bmm import import_projection

    p = MlaBmmProblem(3, 16, 192, 512, 256)
    program = read_linalg(import_projection(p, (1536, 512, 1)), fuse_special=True)
    with pytest.raises(ValueError, match="destination layout"):
        bind_kc(program=program, nc=64)


@pytest.mark.parametrize("tokens", [1, 7, 8])
def test_kc_rotary_contract(tokens):
    from aic.targets.nvgpu.linalg import read_linalg
    from aic.targets.nvgpu.common.contracts import match_bmm
    from aic.importer.mla.bmm import import_projection
    from aic.core.errors import PolyUnsupported

    p = MlaBmmProblem(tokens, 16, 192, 512, 256)
    layout = (512, 8192, 1)
    source = import_projection(p, layout, table_rows=257)
    prog = read_linalg(source, fuse_special=True, chip="sm_100a")
    assert match_bmm(prog, table_rows=257) == (p, layout)
    with pytest.raises(PolyUnsupported):
        match_bmm(prog)
    with pytest.raises(PolyUnsupported):
        match_bmm(prog, table_rows=256)
    _, dot, _, rot = prog.stmts
    prefix = dot.ins[0].array
    suffix = rot.ins[0].array
    for obj, key, value in (
        (prog, "func_args", prog.func_args[:-2] + prog.func_args[-2:][::-1]),
        (prog, "stmts", prog.stmts[:-1]),
        (prefix, "view", (prefix.view[0], [0, 0, 1])),
        (suffix, "view", (suffix.view[0], [0, 0, 191])),
        (suffix, "view", (prefix, [0, 0, 192])),
        (rot.ins[1], "dims", [1]),
        (rot, "captures", rot.captures[::-1]),
        (rot, "body", rot.body[:-1]),
        (rot, "yield_name", rot.in_args[0]),
        (rot.out.array, "strides", None),
    ):
        old = getattr(obj, key)
        setattr(obj, key, value)
        with pytest.raises(PolyUnsupported):
            match_bmm(prog, table_rows=257)
        setattr(obj, key, old)
    for nc in (32, 64):
        plan = lower_kc(p, nc, rope=True, direct_x=True, aligned_x=True)
        assert plan.grid == (512 // nc + 1, 16, 1)
        assert plan.rotary_vectors == 8 and plan.block[0] >= tokens * plan.rotary_vectors
        _, text = emit_bmm(plan, "mla_bmm_kc_rope")
        assert text.index("griddepcontrol wait") < text.index("llvm.load")
        assert text.index("griddepcontrol wait") < text.index("nvvm.cp.async")
        assert text.rindex("llvm.store") < text.index("griddepcontrol launch_dependents")


@pytest.mark.parametrize("tokens", [1, 4, 8])
def test_gathered_postmix_contract(tokens):
    from aic.targets.nvgpu.linalg import read_linalg
    from aic.targets.nvgpu.common.contracts import match_postmix, match_bmm
    from aic.importer.mla.bmm import import_postmix
    from aic.core.errors import PolyUnsupported
    from aic.core.codegen.nvgpu.sm100.mla.bmm_lowering import lower_gathered_postmix

    prog = read_linalg(import_postmix(tokens), fuse_special=True, chip="sm_100a")
    problem = match_postmix(prog)
    assert problem == MlaBmmProblem(16, tokens, 64, 256, 64)
    with pytest.raises(PolyUnsupported):
        match_bmm(prog)
    fill, dot, store = prog.stmts
    for obj, key, value in (
        (dot.ins[0], "dims", [0, 3]),
        (dot.ins[1], "dims", [0, 3, 2]),
        (dot, "out_read", False),
        (dot, "body", dot.body[:-1]),
        (dot, "captures", [dot.ins[0].array]),
        (fill, "yield_name", "bad"),
        (store.out.array, "strides", [256, tokens * 256, 1]),
        (store, "yield_name", "bad"),
        (prog, "stmts", [fill, dot, store, store]),
    ):
        saved = getattr(obj, key)
        setattr(obj, key, value)
        with pytest.raises(PolyUnsupported):
            match_postmix(prog)
        setattr(obj, key, saved)
    for nc in (32, 64):
        plan = lower_gathered_postmix(tokens, nc)
        assert plan.problem == problem and plan.split_rows and plan.head_major
        assert plan.grid[0] * plan.nc == 256 and plan.grid[1:] == (tokens, 1)
        assert plan.block[0] == 4 * plan.nc == plan.chunk * (plan.nc // 8)
        _, text = emit_bmm(plan, "mla_postmix_bmm")
        assert text.count("nvvm.mma.sync") == 4
        assert text.index("griddepcontrol wait") < text.index("nvvm.cp.async")
        assert text.rindex("llvm.store") < text.index("griddepcontrol launch_dependents")
