"""Schedule coverage for shared postmix weights and dynamic attention."""
import pytest

from aic.core.codegen.nvgpu.sm100.mla.bmm_lowering import lower_postmix


@pytest.mark.parametrize("tokens", [1, 6, 8])
def test_postmix(tokens):
    plan = lower_postmix(tokens)
    assert plan.postmix and plan.problem.tokens == 16
    assert plan.grid == (256 // plan.nc, tokens, 1)
    assert plan.output_stride == (4096, 256, 1)
    assert plan.smem == (2 * plan.nc + 16) * 64
    assert plan.block == (2 * plan.nc, 1, 1)


@pytest.mark.parametrize("tokens", [False, 0, 9, 6.0])
def test_invalid_tokens(tokens):
    with pytest.raises(ValueError):
        lower_postmix(tokens)


@pytest.mark.parametrize("tokens", [1, 2, 6, 8])
@pytest.mark.parametrize("nc", [32, 64])
def test_gathered_postmix(tokens, nc):
    plan = lower_postmix(tokens, nc, head_major=True)
    assert plan.head_major and plan.postmix
    assert not lower_postmix(tokens).head_major
    assert plan.grid == (256 // nc, tokens, 1)
    assert plan.block == (2 * nc, 1, 1)
    assert plan.smem == 64 * (2 * nc + 16)
    assert plan.output_stride == (4096, 256, 1)


@pytest.mark.parametrize("nc", [False, 16, 32.0, 128])
def test_invalid_postmix_tile(nc):
    with pytest.raises(ValueError):
        lower_postmix(6, nc, head_major=True)


@pytest.mark.parametrize("tokens", [1, 6, 8])
def test_local_attention_layout(tokens):
    from aic.targets.nvgpu.linalg import read_linalg
    from aic.targets.nvgpu.common.contracts import match_postmix
    from aic.importer.mla.bmm import import_postmix
    from aic.core.errors import PolyUnsupported

    for head_major in (False, True):
        text = import_postmix(tokens, head_major=head_major)
        program = read_linalg(text, fuse_special=True, chip="sm_100a")
        assert match_postmix(program, head_major=head_major) == lower_postmix(tokens).problem
        with pytest.raises(PolyUnsupported):
            match_postmix(program, head_major=not head_major)


@pytest.mark.parametrize("tokens", [1, 6, 8])
def test_stage_ownership(tokens):
    from aic.core.codegen.nvgpu.sm100.mla.fusion import emit_kvprep, emit_query_rope
    from aic.problems.mla.kvprep import KvPrepProblem
    from aic.core.codegen.nvgpu.sm100.mla.cache_lowering import lower_kvprep
    from aic.core.codegen.nvgpu.sm100.mla.decode_lowering import lower_query_rope

    prep = lower_kvprep(KvPrepProblem(tokens, 1600, 1024, 1e-6, 656, False, False))
    both = lower_kvprep(prep.problem, with_query=True)
    assert both.grid == (tokens, 2, 1)
    rotation = lower_query_rope(tokens)
    assert prep.grid == rotation.grid == (tokens, 1, 1)
    assert prep.block == rotation.block == (16 * 8, 1, 1)
    for _, text in (emit_kvprep(plan=prep), emit_kvprep(plan=both), emit_query_rope(rotation)):
        assert text.index("griddepcontrol wait") < text.index("llvm.load")
        assert text.rindex("llvm.store") < text.index("griddepcontrol launch_dependents")
