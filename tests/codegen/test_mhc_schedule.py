"""Check mHC launch boundaries independently of the SGLang registration."""
from types import SimpleNamespace

import pytest
import torch

from aic.core.codegen.nvgpu.sm100.mhc.lowering import lower_mhc
from aic.problems.mhc.ar import MhcProblem
from aic.module.mhc import try_mhc
from aic.sched.nvgpu.sm100.mhc.ar import mhc_schedule


@pytest.mark.parametrize("world", [0, 1, 4, 8])
@pytest.mark.parametrize("comb,logits", [(False, False), (True, False), (True, True), (False, True)])
def test_schedule(world, comb, logits):
    problem = MhcProblem(7, world, comb, logits)
    plan = lower_mhc(problem, mhc_schedule(problem))
    assert plan.grid == (16, 7, 1)
    assert plan.block == (288 if world or comb or not logits else 256, 1, 1)
    assert plan.tensors == (15 if world else 14)


@pytest.mark.parametrize("tokens,world", [(0, 0), (8, 4), (1, -1), (1, 9)])
def test_decline(tokens, world):
    assert mhc_schedule(MhcProblem(tokens, world, False, False)) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_unsupported_bindings():
    def tensor(*shape, dtype=torch.float32):
        return torch.ones(shape, dtype=dtype, device="cuda")

    args = [tensor(1, 4096, dtype=torch.bfloat16), tensor(1, 4, 4096, dtype=torch.bfloat16),
            tensor(1, 4), tensor(1, 4, 4), tensor(24, 16384), tensor(3), tensor(24),
            tensor(4096, dtype=torch.bfloat16)]
    params = (1e-6, 1e-6, 1e-6, 2., 20, 1e-6)
    for index, value in [(0, torch._neg_view(args[0])), (0, tensor(4097, dtype=torch.bfloat16)[1:].view_as(args[0])),
                         (5, tensor(2)), (6, tensor(23))]:
        bad = args.copy()
        bad[index] = value
        assert try_mhc(*bad, *params) is None
    workspace = SimpleNamespace(peer_ptrs=torch.tensor([args[0].data_ptr()]), counters=tensor(15, dtype=torch.int32),
                                slot_bytes=8192, tp_rank=0)
    assert try_mhc(*args, *params, workspace) is None
    assert torch.all(workspace.counters == 1)

    # Reject malformed bindings before looking up a launcher or doing peer IO.
    from aic.module.mhc.mhc import _covered

    storage = tensor(16384, dtype=torch.int32)
    workspace.counters = storage[:16]
    assert not _covered(*args, workspace)  # peer slot overlaps x
    workspace.peer_ptrs = torch.tensor([storage.data_ptr()])
    assert not _covered(*args, workspace)  # counter inside first slot
    workspace.counters = storage[-16:]
    assert _covered(*args, workspace)
    workspace.peer_ptrs = torch.tensor([storage.data_ptr(), storage.data_ptr() + 16384])
    assert not _covered(*args, workspace)  # phase two overlaps the next peer
    workspace.peer_ptrs = workspace.peer_ptrs[:1]
    workspace.counters = args[1].view(torch.int32).flatten()[8:24]
    assert not _covered(*args, workspace)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("tokens,failure", [(1, "missing"), (1, "error"), (1, "unset"), (8, "error")])
def test_unresolved_collective(monkeypatch, tokens, failure):
    from unittest.mock import Mock
    from aic.module.mhc import mhc

    def tensor(*shape, dtype=torch.float32):
        return torch.ones(shape, dtype=dtype, device="cuda")

    args = (tensor(tokens, 4096, dtype=torch.bfloat16), tensor(tokens, 4, 4096, dtype=torch.bfloat16),
            tensor(tokens, 4), tensor(tokens, 4, 4), tensor(24, 16384), tensor(3), tensor(24),
            tensor(4096, dtype=torch.bfloat16), 1e-6, 1e-6, 1e-6, 2., 20, 1e-6)
    flags = dict(workspace_id=17, comb_is_logits=True, return_logits=True)
    lookup = Mock(return_value=None, side_effect=ModuleNotFoundError if failure == "error" else None)
    original = Mock()
    native = Mock()
    monkeypatch.setattr(mhc, "_workspace_resolver", None if failure == "unset" else lookup)
    monkeypatch.setattr(mhc, "_original", original)
    monkeypatch.setattr(mhc, "try_mhc", native)
    assert mhc.aic_fused_all_reduce_mhc(*args, **flags) is original.return_value
    original.assert_called_once_with(*args, **flags)
    native.assert_not_called()
    if tokens == 1 and failure != "unset":
        lookup.assert_called_once_with(17)
    else:
        lookup.assert_not_called()


def test_registry_declines_before_compilation():
    from aic.core.implementations import implementations
    from aic.targets.nvgpu.sm100 import mhc  # noqa: F401

    for world, binding in ((4, None), (0, (8192, 0, 16, (16,))), (1, (8176, 0, 16, (16,))),
                           (2, (8192, 0, 16, (16, 16384))), (1, (8192, 0, 15, (16,)))):
        assert implementations.bind(
            "mhc_ar", backend="nvgpu", route="kernel", exact=True,
            problem=MhcProblem(1, world, True, True),
            scalars=(1e-6, 1e-6, 1e-6, 2., 20, 1e-6), binding=binding,
        ) is None
