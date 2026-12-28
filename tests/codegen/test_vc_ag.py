import pytest

from aic.core.codegen.nvgpu.sm100.mla.bmm_lowering import lower_vc_ag


@pytest.mark.parametrize("tokens", [1, 5, 6, 8])
@pytest.mark.parametrize("nc", [32, 64])
@pytest.mark.parametrize("blocks", [64, 152])
def test_tile_coverage(tokens, nc, blocks):
    plan = lower_vc_ag(tokens, 4, blocks, tokens * 8192, nc)
    assert plan.tiles * nc == 16 * 256
    assert plan.vectors * 8 == tokens * 16 * 256
    assert plan.vc.block == (2 * nc, 1, 1)
    pitch = 1040 if nc == 64 and tokens >= 6 else 0
    assert plan.vc.x_pitch == pitch
    assert plan.smem == 512 * (2 * nc + 16) + tokens * (nc * 2 + pitch)
    assert plan.push.blocks == blocks and plan.push.pdl


@pytest.mark.parametrize("args", [(0, 4, 64, 8192), (9, 4, 64, 1 << 20), (1, 4, 0, 8192),
                                  (1, 2, 64, 8192), (8, 4, 64, 65520), (1, 4, 64, 8192, 16)])
def test_invalid_plan(args):
    with pytest.raises(ValueError):
        lower_vc_ag(*args)


def test_verify_local_projection_before_gather(monkeypatch):
    from aic.core.implementations import implementations
    from aic.targets.nvgpu.linalg import read_linalg
    from aic.targets.nvgpu.sm100.mla import vc_binding
    from aic.importer.mla.bmm import import_projection

    plan = lower_vc_ag(2, 4, 64, 65536)
    monkeypatch.setattr(vc_binding, "load_kernels", lambda text: text)
    monkeypatch.setattr(vc_binding, "Launcher", lambda *args, **kw: (args, kw))

    def bind(stride, rank):
        source = import_projection(plan.vc.problem, stride)
        program = read_linalg(source, fuse_special=True, chip="sm_100a")
        return implementations.bind("mla_vc_ag", backend="nvgpu", route="kernel", exact=True,
                                    program=program, world=4, rank=rank, blocks=64, slot_bytes=65536, nc=32)

    args, kw = bind(plan.vc.output_stride, 2)
    assert args[1:] == ("mla_vc_ag", (64, 1, 1), plan.vc.block, plan.smem, 9)
    assert kw == dict(scalars=(2, 65536), pdl=True)
    with pytest.raises(ValueError):
        bind((256, 4096, 1), 2)
    with pytest.raises(ValueError):
        bind(plan.vc.output_stride, 4)
