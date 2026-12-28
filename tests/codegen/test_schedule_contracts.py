"""Explicit schedules must have one interpretation from parsing to launch."""

import ast
from importlib.util import resolve_name
from pathlib import Path

import pytest

from aic.core.codegen.nvgpu.matmul.lowering import lower_schedule, validate_explicit
from aic.core.codegen.nvgpu.matmul.tcgen05.fp8_lowering import validate_fp8
from aic.core.codegen.nvgpu.sm100.hca.input_lowering import gate_layout
from aic.core.codegen.nvgpu.sm100.hca.lowering import lower_partial
from aic.problems.hca.core import CoreProblem
from aic.problems.hca.kvgate import KvGateProblem
from aic.problems.matmul import MatmulProblem
from aic.core.errors import PolyUnsupported
from aic.sched.attention import plan_of
from aic.sched.ir import Program, SchemaError, attention_mma, fp8_gemm_mma, fp8_gemm_tcgen05, matmul_fma, matmul_tc
from aic.sched.lower import Plan, active_plan
from aic.sched.nvgpu.common.attention import select_attention
from aic.sched.nvgpu.common.mma_sync import select_batched
from aic.sched.nvgpu.common.schedule import MmaSyncSchedule, SimtSchedule
from aic.sched.nvgpu.sm100.matmul.fp8 import decode_fp8, fp8_schedule
from aic.sched.nvgpu.sm100.mla.indexer_policy import select
from aic.sched.nvgpu.target import A100, B200

PROBLEM = MatmulProblem(4096, 4096, 4096)


def contraction(program):
    return Plan(program).schedule(PROBLEM)


@pytest.mark.parametrize("factory,decode", [
    (matmul_fma, contraction), (matmul_tc, contraction), (attention_mma, plan_of),
    (fp8_gemm_mma, decode_fp8), (fp8_gemm_tcgen05, decode_fp8),
])
def test_one_interpretation(factory, decode):
    program = Program.from_text(factory().to_text())
    decode(program)
    for i, (op, attrs) in enumerate(program.ops):
        duplicate = factory().add(op, **attrs)
        with pytest.raises(PolyUnsupported, match="duplicate"):
            decode(duplicate)
        if op not in ("constrain", "raster"):
            missing = factory()
            del missing.ops[i]
            with pytest.raises(PolyUnsupported):
                decode(missing)
    for invalid, family in ((matmul_tc, contraction), (attention_mma, plan_of), (fp8_gemm_tcgen05, decode_fp8)):
        if decode is not family:
            with pytest.raises(PolyUnsupported):
                decode(invalid())


@pytest.mark.parametrize("text", [
    "arbitrary text", "module {}", matmul_fma().to_text() * 2,
    matmul_fma().to_text().replace("sym_name", "other"),
    matmul_fma().to_text().replace("sym_name", "extra = 1, sym_name"),
])
def test_invalid_container(text):
    with pytest.raises(SchemaError):
        Program.from_text(text)


def test_bad_types_and_incomplete_schedule():
    with pytest.raises(SchemaError):
        Program().add("tile", level="block", sizes=[True, 64, 64])
    with pytest.raises(PolyUnsupported):
        contraction(Program().add("tile", level="block", sizes=[128, 128, 16]))


@pytest.mark.parametrize("program", [
    matmul_tc(warp=(0, 64)), matmul_tc(block=(64, 64)), matmul_tc(stages=-1),
    matmul_tc(min_blocks=3), matmul_fma(maxreg=128), matmul_tc(group_m=0),
    matmul_tc(stages=0, swizzle=False, round="trunc"), matmul_tc(at="invalid"),
    matmul_tc().add("tile", level="thread", sizes=[1, 1]),
])
def test_unsupported_contraction(program):
    with pytest.raises(PolyUnsupported):
        contraction(program)


@pytest.mark.parametrize("op,operand,changes", [
    ("promote", "B", {"stages": 2}), ("promote", "A", {"copy": "sync"}),
    ("promote", "B", {"vec": 8}), ("fragment", "B", {"round": "trunc"}),
    ("fragment", "B", {"at": "load"}), ("instr", None, {"op": "invalid"}),
    ("instr", None, {"pipe": 2}),
])
def test_invalid_operand_or_instruction(op, operand, changes):
    program = matmul_tc()
    next(a for name, a in program.ops if name == op and a.get("operand") == operand).update(changes)
    with pytest.raises(PolyUnsupported):
        contraction(Program.from_text(program.to_text()))


def test_explicit_precision_and_target_limits():
    with pytest.raises(PolyUnsupported, match="TF32"):
        Plan(matmul_tc()).schedule(PROBLEM, tf32=False)
    plan = lower_schedule(PROBLEM, contraction(matmul_tc(block=(128, 256, 32))))[1]
    with pytest.raises(PolyUnsupported, match="shared"):
        lower_schedule(PROBLEM, contraction(matmul_tc(block=(128, 256, 32), stages=5)))
    with pytest.raises(PolyUnsupported, match="shared"):
        validate_explicit(plan, A100)
    validate_explicit(plan, B200)


def test_override_reload(tmp_path, monkeypatch):
    path = tmp_path / "schedule.mlir"
    monkeypatch.setenv("AIC_SCHED", str(path))
    monkeypatch.setenv("AIC_TILING_MODE", "manual")
    for factory, cls in [(matmul_tc, MmaSyncSchedule), (matmul_fma, SimtSchedule)]:
        path.write_text(factory().to_text())
        assert isinstance(active_plan().schedule(PROBLEM), cls)
    monkeypatch.setenv("AIC_TILING_MODE", "isl")
    with pytest.raises(ValueError, match="conflicts"):
        active_plan()
    path.write_text('{"version":1,"decisions":{"key":2}}')
    assert select(path, "key") == 2
    path.write_text('{"version":1,"decisions":{"key":4}}')
    assert select(path, "key") == 4


def test_policy_snapshot(monkeypatch):
    monkeypatch.setenv("AIC_TC_STAGES", "3")
    monkeypatch.setenv("AIC_MM_OPT", "dbuf")
    mma = MmaSyncSchedule((128, 128, 16, 2, 2))
    simt = contraction(matmul_fma())
    explicit = contraction(matmul_tc())
    monkeypatch.setenv("AIC_TC_STAGES", "6")
    monkeypatch.setenv("AIC_MM_OPT", "")
    for schedule, stages in [(mma, 3), (simt, 2), (explicit, 4)]:
        assert lower_schedule(PROBLEM, schedule)[1].geometry.pipeline.stages == stages


def test_fp8_file_rejects_foreign_or_duplicate_tile(tmp_path, monkeypatch):
    path = tmp_path / "fp8.mlir"
    monkeypatch.setenv("AIC_FP8_SCHED", str(path))
    monkeypatch.setenv("AIC_TILING_MODE", "default")
    for prog in (matmul_tc(), fp8_gemm_tcgen05().add("tile", level="block", sizes=[128, 999, 128])):
        path.write_text(prog.to_text())
        with pytest.raises(PolyUnsupported):
            fp8_schedule(dict(M=1024, N=1024, K=1024, scales="tensor"), 152)


@pytest.mark.parametrize("program,scaled", [
    (fp8_gemm_tcgen05(999, 4, 2), "tensor"), (fp8_gemm_tcgen05(256, 8, 2), "row"),
    (fp8_gemm_tcgen05(32, 10, 1), "row"), (fp8_gemm_tcgen05(96, 4, 2), "block"),
    (fp8_gemm_mma(), "block"),
])
def test_invalid_fp8_storage(program, scaled):
    with pytest.raises(PolyUnsupported):
        validate_fp8(decode_fp8(program), (1024, 1024, 512), scaled)


def test_attention_and_batch_use_target_sms():
    for select_for in (lambda sms: select_attention(8, 128, 8192, sms=sms),
                       lambda sms: select_batched(8, 128, 1024, 16384, sms=sms)):
        assert select_for(A100.sms) != select_for(B200.sms)
        assert select_for(B200.sms // 2) != select_for(B200.sms)


def test_semantics_and_reduction_order():
    problem = CoreProblem(3, 74752, 18, 37376)
    assert lower_partial(problem)["SCALE"] == problem.scale == 512 ** -0.5
    for t in (1, 8, 9, 15, 16):
        plan = gate_layout(KvGateProblem(t, 1024, 4096, 4096))
        assert plan.split == (t <= 8 or t == 16)


def test_schedule_has_no_physical_backend_dependency():
    root = Path(__file__).resolve().parents[2] / "aic" / "sched"
    prefix = "aic.sched.nvgpu.sm100."
    businesses = {"mlp", "mla", "hca", "mhc"}
    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text())
        package = ".".join(path.parent.relative_to(root.parents[1]).parts)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                source = resolve_name("." * node.level + (node.module or ""), package)
                imports = [source + "." + name.name for name in node.names]
            elif isinstance(node, ast.Import):
                imports = [name.name for name in node.names]
            else:
                continue
            for name in imports:
                assert not {"codegen", "module", "runtime"}.intersection(name.split(".")), (path, name)
                if name.startswith(prefix) and name[len(prefix):].split(".")[0] in businesses:
                    if path != root / "nvgpu/sm100/projection/select.py":
                        owner = name[len(prefix):].split(".")[0]
                        assert (package + ".").startswith(prefix + owner + "."), (path, name)
        if path.is_relative_to(root / "nvgpu" / "sm100"):
            for node in tree.body:
                if isinstance(node, ast.ClassDef):
                    assert not node.name.endswith("Plan"), path
                if isinstance(node, ast.FunctionDef):
                    assert not node.name.startswith(("lower_", "bind_")), path


def test_automatic_selector_has_priority_over_legacy_flag(monkeypatch):
    from aic.sched.nvgpu.sm100.matmul.fp8 import select_fp8_gemm

    monkeypatch.setenv("AIC_SELECT", "heuristic")
    monkeypatch.setenv("AIC_TILING_MODE", "isl")
    assert select_fp8_gemm(16, 16, 64)[2] == 0
    monkeypatch.setenv("AIC_TILING_MODE", "heuristic")
    assert select_fp8_gemm(16, 16, 64) is None


def test_explicit_barriers_count_against_shared_memory():
    from aic.core.codegen.nvgpu.matmul.lowering import smem_bytes

    program = matmul_tc()
    plain = lower_schedule(PROBLEM, contraction(program))[1]
    next(attrs for op, attrs in program.ops if op == "instr")["mbar"] = 1
    barriers = lower_schedule(PROBLEM, contraction(program))[1]
    assert smem_bytes(barriers) == smem_bytes(plain) + 4 * 2 * 8


def test_fp8_ranking_excludes_incomplete_pair_vectors():
    from aic.sched.nvgpu.sm100.matmul.fp8_cost import rank_fp8

    candidates = rank_fp8(256, 48, 128)
    assert [cfg[0] for _, cfg, _ in candidates] == [0]
