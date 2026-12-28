"""C128 cache geometry and fallback boundaries."""

from types import SimpleNamespace

import pytest
import torch

from aic.core.codegen.nvgpu.sm100.hca.c128 import nrs_page_bytes
from aic.problems.hca.c128 import NormStoreProblem
from aic.integration.sglang.c128_adapter import c128_scope
from aic.module.hca.c128 import NormRopeStore, UnsupportedBuffer
from aic.core.codegen.nvgpu.sm100.hca.input_lowering import lower_norm_store


def test_geometry():
    assert nrs_page_bytes(1) == 1728
    assert lower_norm_store(NormStoreProblem(6, 128, 1, 1e-6)).threads == 256
    for args in [(-1, 128, 1, 1e-6), (1, 4, 1, 1e-6), (1, 128, 2, 1e-6), (1, 128, 1, float("nan"))]:
        with pytest.raises(ValueError):
            lower_norm_store(NormStoreProblem(*args))


@pytest.mark.parametrize("options", [{"layout": "unknown"}, {"fp8_2buff": True},
                                     {"use_fp4": True}, {"bf16_store": True}, {"kvcache_scale": 1}])
def test_options(options, monkeypatch):
    cv2 = pytest.importorskip("sglang.srt.layers.attention.dsv4.compressor_v2")
    monkeypatch.setenv("AIC_HCA_C128", "1")

    def stub(*args, **kw):
        return args, kw

    forward = cv2.compress_forward
    monkeypatch.setattr(cv2, "compress_norm_rope_store", stub)
    plan = SimpleNamespace(is_decode=False, compress_ratio=128)
    kwargs = dict(norm_weight=None, norm_eps=1e-6, freq_cis=None, out_loc=None,
                  kvcache=None, page_size=2, **options)
    with c128_scope():
        assert cv2.compress_norm_rope_store is not stub
        assert cv2.compress_norm_rope_store(None, plan, **kwargs) == ((None, plan), kwargs)
    assert cv2.compress_norm_rope_store is stub and cv2.compress_forward is forward
    with pytest.raises(RuntimeError, match="scope exit"):
        with c128_scope():
            raise RuntimeError("scope exit")
    assert cv2.compress_norm_rope_store is stub and cv2.compress_forward is forward


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0), reason="SM100")
def test_cache_alias():
    store = NormRopeStore(1e-6, 1)
    kv = torch.zeros((1, 512), device="cuda")
    pc = torch.full((1, 16), 255, dtype=torch.uint8, device="cuda")
    freq = torch.ones((1, 64), device="cuda")
    loc = torch.zeros(1, dtype=torch.int64, device="cuda")
    cache = kv.view(torch.uint8)[:, :1728]
    with pytest.raises(UnsupportedBuffer):
        store(kv, pc, kv[0], freq, loc, cache)
    assert not store.cache
