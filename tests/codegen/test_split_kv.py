"""Exercise physical KV partitions independently of the graph matcher."""

import pytest
import torch

from aic.core.codegen.nvgpu.attention import mma_sync
from aic.core.codegen.nvgpu.attention.lowering import lower_attention
from aic.targets.nvgpu.attention.runtime import allocate_workspace
from aic.core.dtypes import bfloat16
from aic.problems.attention import AttentionProblem
from aic.core.errors import PolyUnsupported
from aic.sched.ir import attention_mma


def problem(rows):
    return AttentionProblem(2, 16, rows, bfloat16, 1., 0, 1, "textbook")


@pytest.mark.parametrize("tiles,requested,actual", [(1, 8, 1), (7, 1, 1), (7, 5, 4), (7, 9, 7), (32, 16, 16)])
def test_workspace(tiles, requested, actual):
    schedule = attention_mma(bfloat16, heads=16, splits=requested)
    plan = mma_sync.lower(problem(tiles * 32), schedule, "sm_100a")
    assert plan.splits == actual
    rows = 2 * actual * 16
    q = torch.empty(0, dtype=torch.bfloat16)
    partials, stats = allocate_workspace(q, plan)
    assert partials.dtype == stats.dtype == torch.float32
    assert partials.numel() == rows * 512 and stats.numel() == rows * 2
    assert stats.data_ptr() == partials.data_ptr() + partials.numel() * 4
    assert stats.untyped_storage().nbytes() == plan.workspace_bytes == rows * 514 * 4
    other, _ = allocate_workspace(q, plan)
    assert partials.data_ptr() != other.data_ptr()


@pytest.mark.parametrize("splits", [-1, 0])
def test_invalid_count(splits):
    with pytest.raises(PolyUnsupported):
        mma_sync.lower(problem(224), attention_mma(bfloat16, heads=16, splits=splits), "sm_100a")


def test_default_and_override(monkeypatch, tmp_path):
    monkeypatch.setenv("AIC_TILING_MODE", "default")
    monkeypatch.delenv("AIC_ATTN_SCHED", raising=False)
    _, plan = lower_attention(problem(1024), "sm_100a")
    assert plan.splits == 16
    path = tmp_path / "split.mlir"
    path.write_text(attention_mma(bfloat16, heads=16, splits=32).to_text())
    monkeypatch.setenv("AIC_ATTN_SCHED", str(path))
    _, manual = lower_attention(problem(1024), "sm_100a")
    assert manual.splits == 32
    assert manual.workspace_bytes == 2 * plan.workspace_bytes
