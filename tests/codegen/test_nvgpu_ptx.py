"""Check PTX post-lowering against both the driver ABI and optional hints."""

from types import SimpleNamespace

import pytest

from aic.core.codegen.nvgpu.common.ptx import finalize_kernels, tensor_map_param
from aic.targets.nvgpu import runtime


def _entry(name):
    return f""".visible .entry {name}(
    .param .u64 .ptr .align 1 {name}_param_0,
    .param .u64 .ptr .align 1 {name}_param_1
)
{{
    ld.param::entry.b64 %rd1, [{name}_param_0];
    ld.param.b64 %rd2, [{name}_param_1];
    cvta.to.global.u64 %rd3, %rd1;
    add.s64 %rd4, %rd3, %rd9;
    ld.global.b32 %r0, [%rd2];
    ld.global.v2.b32 {{%r1, %r2}}, [%rd4+16];
    ld.global.b32 %r3, [%rd3];
    ld.global.ca.b32 %r4, [%rd3];
    ld.global.b32 %r5, [%rd8];
    st.global.b32 [%rd3], %r0;
}}
"""


def test_streaming_loads_are_scoped_and_idempotent():
    spec = SimpleNamespace(name="k1", elementwise_plan=SimpleNamespace(streaming_params=(0,)))
    text = _entry("k10") + _entry("k1")
    hint = "ld.global.L1::no_allocate.L2::256B."
    patched = finalize_kernels(text, [spec])
    assert patched.startswith(_entry("k10"))
    assert patched.count(hint) == 2
    assert hint + "v2.b32" in patched and hint + "b32 %r3" in patched
    assert patched.replace(hint, "ld.global.") == text
    assert finalize_kernels(patched, [spec]) == patched
    # A multiply defined address cannot be attributed to one input.
    ambiguous = text.replace("    add.s64", "    mov.u64 %rd3, %rd2;\n    add.s64")
    assert finalize_kernels(ambiguous, [spec]) == ambiguous


def test_tensor_map_is_required_and_scoped():
    text = _entry("k1") + _entry("k10")
    result = tensor_map_param(text, 1, 128, name="k1")
    assert result.endswith(_entry("k10"))
    assert ".param .align 64 .b8 k1_param_1[128]" in result
    assert "cvta.param.u64" in result
    for invalid in (result, _entry("k10"), text.replace("ld.param.b64", "other")):
        with pytest.raises(RuntimeError, match="tensor map parameter"):
            tensor_map_param(invalid, 1, 128, name="k1")


def test_compile_module_patches_before_dump_and_load(tmp_path, monkeypatch):
    text = _entry("k1")
    monkeypatch.setattr(runtime, "compile_to_ptx", lambda *args: text)
    loaded = []
    monkeypatch.setattr(runtime, "PtxModule", loaded.append)
    with pytest.raises(RuntimeError, match="tensor map parameter"):
        runtime.compile_module("source", patch=lambda ptx: tensor_map_param(ptx, 9, 128))
    assert not loaded
    image = tmp_path / "experiment.cubin"
    image.write_bytes(b"custom")
    runtime.compile_module("source", patch=lambda ptx: tensor_map_param(ptx, 1, 128), dump_dir=tmp_path, cubin=image)
    assert loaded == [b"custom"]
    assert (tmp_path / "gpu_kernels.mlir").read_text() == "source"
    assert (tmp_path / "kernels.ptx").read_text() == tensor_map_param(text, 1, 128)
