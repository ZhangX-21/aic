"""Head-major Postmix and grouped quantization share one CTA."""
import pytest

from aic.core.codegen.nvgpu.sm100.mla.bmm_lowering import lower_postmix, lower_postmix_gate


@pytest.mark.parametrize("tokens", [1, 8])
@pytest.mark.parametrize("nc", [32, 64])
def test_postmix_gate_layout(tokens, nc):
    plain = lower_postmix(tokens, nc, head_major=True)
    fused = lower_postmix_gate(tokens, nc)
    assert fused.head_major and fused.postmix
    assert fused.grid == (256 // nc, tokens, 1)
    assert fused.block == (16 * nc // 8, 1, 1)
    assert fused.gate_pitch == 2 * (nc + 8)
    assert fused.smem == plain.smem + 16 * fused.gate_pitch
    assert plain.gate_pitch == 0
    assert fused.gate_offset == plain.smem and fused.gate_vectors * 8 == nc
    assert not fused.split_rows
    from aic.core.codegen.nvgpu.sm100.mla.bmm import emit_postmix_gate

    name, text = emit_postmix_gate(fused)
    assert name == "mla_postmix_gate_quant"
    assert text.index("griddepcontrol wait") < min(text.index("llvm.load"), text.index("nvvm.cp.async"))
    assert text.rindex("llvm.store") < text.index("griddepcontrol launch_dependents")
    assert text.count("nvvm.mma.sync") == 8


@pytest.mark.parametrize("tokens,nc", [(0, 32), (9, 32), (1, 16), (True, 64)])
def test_postmix_gate_invalid(tokens, nc):
    with pytest.raises(ValueError):
        lower_postmix_gate(tokens, nc)
