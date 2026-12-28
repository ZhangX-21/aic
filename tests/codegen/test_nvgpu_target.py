"""Admission at schedule, compilation and device binding boundaries."""

import pytest
import torch

from aic.targets.nvgpu import runtime as rt
from aic.core.errors import PolyUnsupported
from aic.sched.nvgpu.target import B200, NvidiaTarget, native_chip, resolve_chip


@pytest.mark.parametrize("chip", ["sm_100", "sm_100a", "sm_100f", "sm_103", "sm_103a", "sm_103f"])
def test_family_and_specific_instructions(chip):
    target = NvidiaTarget(chip)
    assert target.profile == B200
    assert target.supports_tcgen05 == chip.endswith("a")


@pytest.mark.parametrize("chip", ["sm_80", "sm_90a", "sm_120", "sm_100x", ""])
def test_unsupported_target_rejected_before_ir_parsing(monkeypatch, chip):
    with pytest.raises(PolyUnsupported, match="SM100"):
        NvidiaTarget(chip)
    with pytest.raises(PolyUnsupported, match="SM100"):
        rt.compile_to_ptx("invalid IR", chip)
    monkeypatch.setenv("AIC_CHIP", chip)
    with pytest.raises(PolyUnsupported, match="SM100"):
        resolve_chip()


def test_assembler_override_cannot_bypass_target(monkeypatch):
    monkeypatch.setenv("AIC_SM100A_AS", "sm_80")
    with pytest.raises(PolyUnsupported, match="SM100"):
        rt.compile_to_ptx("invalid IR", "sm_100a")


@pytest.mark.parametrize("capability", [(8, 0), (9, 0), (10, 1), (12, 0)])
def test_device_checked_even_with_explicit_target(monkeypatch, capability):
    monkeypatch.delenv("AIC_CHIP", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    with pytest.raises(PolyUnsupported, match="capability"):
        resolve_chip()
    with pytest.raises(PolyUnsupported, match="capability"):
        resolve_chip("sm_100a", torch.device("cuda:0"))
    monkeypatch.setattr(rt.cuda, "driver", lambda: pytest.fail("premature CUDA driver call"))
    with pytest.raises(PolyUnsupported, match="capability"):
        rt.PtxModule(b"offline binary")


def test_offline_target_and_native_specialization(monkeypatch):
    monkeypatch.delenv("AIC_CHIP", raising=False)
    monkeypatch.delenv("AIC_SM100A_AS", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_chip() == "sm_100a"
    assert resolve_chip("sm_103a") == "sm_103a"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for capability, expected in [((10, 0), "sm_100a"), ((10, 3), "sm_103a")]:
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
        assert native_chip(resolve_chip()) == expected
