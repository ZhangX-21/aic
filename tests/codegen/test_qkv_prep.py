import pytest

from aic.problems.hca.qkv_prep import QkvPrepProblem
from aic.core.codegen.nvgpu.sm100.hca.input_lowering import lower_qkv_prep


def test_roles():
    for t in (1, 5, 6, 8):
        plan = lower_qkv_prep(QkvPrepProblem(t, 1024, 1600))
        assert plan.blocks == 2*t and plan.threads == 256
    assert lower_qkv_prep(QkvPrepProblem(6, 1024, 1536, 128)).blocks == 12
    for args in ((1, 1024, 1536, 64), (1, 512, 1536), (1, 1024, 1024), (1, 1024, 1537), (0, 1024, 1536),
                 (9, 1024, 1536), (1, 1024, 1608), (1.0, 1024, 1536)):
        with pytest.raises(ValueError):
            lower_qkv_prep(QkvPrepProblem(*args))


def test_hca_qkv_dispatch(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    import torch
    from aic.module.hca.hca_tail import prepare_qkv
    from aic.module.hca.qkv_prep import PAGE_BYTES, QkvPrep

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("needs SM100")
    op = QkvPrep()
    b = SimpleNamespace(qkv=op, q_eps=1e-6, eps=1e-6,
                        q_norm=torch.ones(1024, device="cuda", dtype=torch.bfloat16),
                        kv_norm=torch.ones(512, device="cuda", dtype=torch.bfloat16),
                        freqs=torch.zeros(4, 64, device="cuda"))
    x = torch.ones(2, 1536, device="cuda", dtype=torch.bfloat16)
    pos = torch.arange(2, device="cuda")
    loc = torch.arange(2, device="cuda", dtype=torch.int32)
    cache = torch.zeros(1, PAGE_BYTES, device="cuda", dtype=torch.uint8)
    original = Mock(return_value=x)

    def reject(page=256, source=x, slots=loc):
        original.reset_mock()
        assert prepare_qkv(b, source, pos, slots, cache, page, original) is x
        original.assert_called_once_with(source, b.q_norm, b.q_eps, b.kv_norm, b.eps, b.freqs,
                                         pos, slots, cache, page, 1024)
        assert not op.cache

    reject(page=128)
    reject(source=cache.view(torch.bfloat16).flatten()[:x.numel()].view_as(x))
    reject(slots=loc.long())
    reject(source=x.new_empty((2, 1608)))
    b.eps = 1e-5
    reject()
    b.eps = 1e-6
    with torch.cuda.stream(torch.cuda.Stream()):
        reject()
    with monkeypatch.context() as ctx:
        ctx.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        reject()
    original.reset_mock()

    from aic.targets.nvgpu import runtime as rt

    driver = Mock()
    driver.cuModuleLoadData.return_value = 700
    with monkeypatch.context() as ctx:
        ctx.setattr(rt.cuda, "driver", lambda: driver)
        with pytest.raises(RuntimeError, match="cuModuleLoadData failed: 700"):
            prepare_qkv(b, x, pos, loc, cache, 256, original)
    driver.cuModuleLoadData.assert_called_once()
    original.assert_not_called()
    assert not op.cache

    with monkeypatch.context() as ctx:
        problem = Mock(wraps=QkvPrepProblem)
        ctx.setattr("aic.module.hca.qkv_prep.QkvPrepProblem", problem)
        validate = Mock(wraps=op._validate_inputs)
        warmup = Mock(wraps=op.warmup)
        ctx.setattr(op, "_validate_inputs", validate)
        ctx.setattr(op, "warmup", warmup)
        for count in (1, 2):
            prepare_qkv(b, x, pos, loc, cache, 256, original)
            assert validate.call_count == warmup.call_count == count
        problem.assert_called_once_with(2, 1024, 1536, 256)
        original.assert_not_called()

    def fail(args):
        args[-1][0, 0] = 1
        raise RuntimeError("after cache write")

    monkeypatch.setattr(op, "warmup", lambda *args: fail)
    with pytest.raises(RuntimeError, match="after cache write"):
        prepare_qkv(b, x, pos, loc, cache, 256, original)
    assert cache[0, 0].item() == 1
    original.assert_not_called()
