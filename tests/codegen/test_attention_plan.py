import pytest

from aic.core.codegen.nvgpu.attention.lowering import lower_attention
from aic.core.dtypes import bfloat16, float16
from aic.problems.attention import AttentionProblem
from aic.core.errors import PolyUnsupported


@pytest.mark.parametrize("h,s", [(0, 32), (16, 0), (17, 32), (16, 33)])
def test_shape(h, s):
    with pytest.raises(PolyUnsupported):
        lower_attention(AttentionProblem(1, h, s, bfloat16, 1., 0, 1, "textbook"))


@pytest.mark.parametrize("chip,h,heads", [("sm_103a", 128, 64), ("sm_100a", 128, 16), ("sm_100a", 80, 16)])
def test_tiles(monkeypatch, chip, h, heads):
    monkeypatch.setenv("AIC_CHIP", chip)
    monkeypatch.setenv("AIC_TILING_MODE", "default")
    _, p = lower_attention(AttentionProblem(1, h, 2048, float16, 1., 0, 1, "textbook"))
    assert p.heads == heads
    assert p.workspace_bytes == h * 16 * 514 * 4


def test_wrong_kv_tile(monkeypatch, tmp_path):
    from aic.sched.ir import attention_mma

    path = tmp_path / "override.mlir"
    path.write_text(attention_mma(bs=64).to_text())
    monkeypatch.setenv("AIC_ATTN_SCHED", str(path))
    with pytest.raises(PolyUnsupported):
        lower_attention(AttentionProblem(1, 128, 2048, bfloat16, 1., 0, 1, "textbook"))


def test_shared_memory_limit(monkeypatch, tmp_path):
    from aic.sched.nvgpu.common.attention import shared_bytes
    from aic.sched.ir import attention_mma
    from aic.sched.nvgpu.target import A100, B200

    assert shared_bytes(48, 2) <= A100.shared_per_block < shared_bytes(48, 3)
    assert shared_bytes(48, 3) == 175104 <= B200.shared_per_block
    problem = AttentionProblem(1, 48, 1024, bfloat16, 1., 0, 1, "textbook")
    path = tmp_path / "override.mlir"
    path.write_text(attention_mma(heads=48, stages=3).to_text())
    monkeypatch.setenv("AIC_ATTN_SCHED", str(path))
    monkeypatch.setenv("AIC_CHIP", "sm_80")
    with pytest.raises(PolyUnsupported, match="SM100"):
        lower_attention(problem)
    _, plan = lower_attention(problem, chip="sm_100a")
    assert (plan.heads, plan.stages) == (48, 3)


def test_legacy_mla_defaults_cannot_compile_sm80():
    from aic.core.codegen.nvgpu.sm80 import mla

    with pytest.raises(PolyUnsupported, match="sm_80"):
        mla.main_kernel(1, 16, 1024, bfloat16, 1, 2, 1, 0.125)
    with pytest.raises(PolyUnsupported, match="sm_80"):
        mla.combine_kernel(1, 16, 1, bfloat16)


def test_split_kv_target_is_bound_once(monkeypatch):
    from aic.core.codegen.nvgpu.attention import mma_sync
    from aic.targets.nvgpu.attention import program
    from aic.sched.ir import attention_mma

    problem = AttentionProblem(1, 48, 1024, bfloat16, 1., 0, 1, "textbook")
    schedule = attention_mma(heads=48, stages=3)
    plan = mma_sync.lower(problem, schedule, "sm_103a")
    monkeypatch.setenv("AIC_CHIP", "sm_80")
    calls = []
    monkeypatch.setattr(program, "kernels_ptx", lambda source, chip: calls.append(chip))
    program.compile_attention(mma_sync, plan)
    assert calls == ["sm_103a", "sm_103a"]
    with pytest.raises(PolyUnsupported, match="SM100"):
        lower_attention(problem)
    with pytest.raises(PolyUnsupported, match="SM100"):
        mma_sync.lower(problem, schedule, "sm_80")


@pytest.mark.parametrize("instructions", [[], ["unknown"], ["unknown", "unknown"]])
def test_backend_rejects_unproven_instruction(instructions):
    from aic.core.codegen.nvgpu.attention.lowering import select_backend
    from aic.sched.ir import Program

    schedule = Program("attention_mma")
    for instruction in instructions:
        schedule.add("instr", op=instruction)
    with pytest.raises(PolyUnsupported, match="instruction"):
        select_backend(schedule)


def test_backend_and_binding(monkeypatch):
    from aic.targets.nvgpu.attention import program as binding, runtime
    from aic.targets.nvgpu.attention.program import AttnProgram

    monkeypatch.setattr(binding, "compile_attention", lambda backend, plan: (object(), object()))
    program = AttnProgram(AttentionProblem(1, 16, 1024, float16, 1., 0, 1, "textbook"), chip="sm_100a")
    assert isinstance(program.runtime, runtime.AttentionRuntime)
    assert program.runtime.plan is program.plan
    assert program.runtime.devices == {}
    assert program.runtime.main is program.main
    assert program.runtime.combine is program.combine


@pytest.mark.parametrize("override", [
    dict(q=0, kv=0), dict(q=1, kv=1), dict(q=-1), dict(kv=2), dict(q=False), dict(kv=1.0),
    dict(scale=float("nan")), dict(scale=float("inf")), dict(scale=-float("inf")),
    dict(scale="1"), dict(scale=True),
])
def test_decode_inputs_rejected_before_emission(monkeypatch, override):
    from aic.core.codegen.nvgpu.attention import mma_sync
    from aic.targets.nvgpu.common.attn import AttnProgram
    from aic.sched.ir import attention_mma

    info = dict(B=1, H=16, S=1024, dtype=bfloat16, scale=0.125, q=0, kv=1, form="textbook")
    info.update(override)
    problem = AttentionProblem(**info)
    monkeypatch.setattr(mma_sync, "emit", lambda plan: pytest.fail("invalid input reached emission"))
    with pytest.raises(PolyUnsupported):
        lower_attention(problem, chip="sm_100a")
    with pytest.raises(PolyUnsupported):
        mma_sync.lower(problem, attention_mma(heads=16), "sm_100a")
    with pytest.raises(PolyUnsupported):
        AttnProgram(info)


def test_decode_preserves_reversed_arguments():
    problem = AttentionProblem(1, 16, 1024, bfloat16, -0.125, 1, 0, "transposed")
    _, plan = lower_attention(problem, chip="sm_100a")
    assert plan.problem == problem
