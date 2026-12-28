"""Selected and directly supplied schedules must be legal before kernel emission."""
from dataclasses import replace

import pytest

from aic.core.codegen.nvgpu.attention import mma_sync
from aic.core.codegen.nvgpu.common.constraints import checked_grid
from aic.core.codegen.nvgpu.matmul.compiler import emit_program
from aic.core.codegen.nvgpu.matmul.lowering import lower_schedule, smem_bytes
from aic.core.codegen.nvgpu.reduction.compiler import plan_reduction
from aic.core.codegen.nvgpu.sm100.communication.lowering import lower_agpush
from aic.core.codegen.nvgpu.sm100.hca.lowering import lower_standalone
from aic.core.codegen.nvgpu.sm100.mhc.lowering import lower_mhc
from aic.core.codegen.nvgpu.sm100.mla.bmm_lowering import lower_kc, lower_vc
from aic.core.codegen.nvgpu.sm100.mla.core_lowering import lower_combine
from aic.core.codegen.nvgpu.sm100.mla.pmqa_lowering import lower_pmqa
from aic.core.codegen.nvgpu.sm100.mla.topk_lowering import lower_topk_split
from aic.core.dtypes import bfloat16, float32
from aic.core.errors import PolyUnsupported
from aic.problems.attention import AttentionProblem
from aic.problems.communication.agpush import PushProblem
from aic.problems.hca.core import CoreProblem
from aic.problems.matmul import MatmulProblem
from aic.problems.mhc.ar import MhcProblem
from aic.problems.mla.bmm import MlaBmmProblem
from aic.problems.mla.combine import MlaCombineProblem
from aic.problems.mla.pmqa import PmqaProblem
from aic.problems.mla.topk import PagedTopkProblem
from aic.problems.reduction import ReductionOp, ReductionProblem
from aic.sched.ir import attention_mma
from aic.sched.nvgpu.common.schedule import MmaSyncSchedule, PersistentSchedule, SimtSchedule, SingleCtaSchedule
from aic.sched.nvgpu.sm100.hca.core import PartialSchedule
from aic.sched.nvgpu.sm100.mhc.ar import MhcSchedule, mhc_schedule
from aic.sched.nvgpu.target import NvidiaTarget
from aic.sched.select import MatmulOptions, select_matmul


TARGET = NvidiaTarget("sm_100a")
PRODUCT = MatmulProblem(1024, 1024, 1024)


@pytest.mark.parametrize("grid", [(0, 1, 1), (1, 65536, 1), (1, 1, 65536), (True, 1, 1), (1, 1.0, 1)])
def test_grid_bounds(grid):
    assert checked_grid(2**31 - 1, 65535, 65535) == (2**31 - 1, 65535, 65535)
    with pytest.raises(PolyUnsupported):
        checked_grid(*grid)


@pytest.mark.parametrize("axis", [0, 1])
def test_automatic_reduction_grid_x(axis):
    def plan(blocks):
        shape = (blocks, 1) if axis else (1, 32 * blocks)
        p = ReductionProblem(shape, axis, ReductionOp.SUM, (float32,), float32)
        return plan_reduction(p, TARGET, 1)

    assert plan(2**31 - 1).grid[0] == 2**31 - 1
    with pytest.raises(PolyUnsupported, match="grid"):
        plan(2**31)


@pytest.mark.parametrize("tf32", [False, True])
def test_manual_tile_checks_resources(monkeypatch, tf32):
    monkeypatch.setenv("AIC_TILING_MODE", "manual")
    if tf32:
        monkeypatch.setenv("AIC_TC_TILE", "128,128,32,2,2")
        monkeypatch.setenv("AIC_TC_STAGES", "16")
    else:
        monkeypatch.setenv("AIC_MM_TILE", "128,128,512,8,8")
    schedule = select_matmul(PRODUCT, TARGET, MatmulOptions(tf32=tf32))
    for bind in (lower_schedule, emit_program):
        with pytest.raises(PolyUnsupported, match="shared memory"):
            bind(PRODUCT, schedule, target=TARGET)


def test_target_and_batch_limits():
    schedule = MmaSyncSchedule((128, 256, 32, 2, 2), {"stages": 4})
    assert smem_bytes(lower_schedule(PRODUCT, schedule, target=TARGET)[1]) == 192 * 1024
    with pytest.raises(PolyUnsupported, match="shared memory"):
        lower_schedule(PRODUCT, replace(schedule, options={"stages": 5}), target=TARGET)
    with pytest.raises(PolyUnsupported, match="grid"):
        lower_schedule(PRODUCT, schedule, target=TARGET, batch=65536)
    with pytest.raises(PolyUnsupported, match="wait_group"):
        lower_schedule(PRODUCT, MmaSyncSchedule((64, 64, 16, 2, 2), {"stages": 10}))
    with pytest.raises(PolyUnsupported, match="shared memory"):
        lower_schedule(PRODUCT, SimtSchedule((128, 128, 64, 8, 8)))


def test_slice_storage_matches_reduction_lifetime():
    simt = SimtSchedule((32, 32, 16, 4, 4), stages=1, k_slices=2)
    assert smem_bytes(lower_schedule(PRODUCT, simt)[1]) == 4 * (64 * 16 + 2 * 32 * 32)
    mma = MmaSyncSchedule((128, 128, 32, 2, 2), {"stages": 3, "multistage": True, "k_slices": 2})
    assert smem_bytes(lower_schedule(PRODUCT, mma)[1]) == 4 * 2 * 128 * 128


@pytest.mark.parametrize("schedule", [
    SingleCtaSchedule(128, 4, 1, parts=0), SingleCtaSchedule(128, 4, 1, parts=True),
    PersistentSchedule(0, 4), PersistentSchedule(4, 99), PersistentSchedule(3, 4, multicast_b=True),
])
def test_tcgen05_rejects_before_emission(schedule):
    with pytest.raises(PolyUnsupported):
        lower_schedule(PRODUCT, schedule, target=TARGET)


@pytest.mark.parametrize("schedule", [SingleCtaSchedule(128, 4, 1), PersistentSchedule(4, 4)])
def test_tf32_launch_matches_plan(schedule):
    with pytest.raises(PolyUnsupported):
        lower_schedule(PRODUCT, schedule, target=NvidiaTarget("sm_100"))
    _, plan = lower_schedule(PRODUCT, schedule, target=TARGET)
    kernel = emit_program(PRODUCT, schedule, target=TARGET).product
    assert (kernel.grid, kernel.smem) == (plan.grid, plan.storage.smem)


@pytest.mark.parametrize("rows", [0, 16, 33])
def test_attention_backend_requires_complete_kv(rows):
    p = AttentionProblem(1, 64, rows, bfloat16, 0.125, 0, 1, "textbook")
    with pytest.raises(PolyUnsupported):
        mma_sync.lower(p, attention_mma(), "sm_100a")


@pytest.mark.parametrize("counters", [2**27, 2**31])
def test_push_grid_and_loop_stride(counters):
    with pytest.raises(ValueError):
        lower_agpush(PushProblem(4, 8, bfloat16), counters=counters, slot_bytes=16, specialize=False)


def test_partial_mode_and_serial():
    p = CoreProblem(1, 128 * 584, 1, 64 * 584)
    for mode, schedule in [(True, PartialSchedule(18, False)), (1, PartialSchedule(18, 1))]:
        with pytest.raises(ValueError):
            lower_standalone(p, mode, schedule)


def test_mhc_schedule_and_binding_agree():
    p = MhcProblem(1, 0, False, False)
    for invalid in (replace(p, tokens=1.5), replace(p, world=True), replace(p, comb_logits=1)):
        assert mhc_schedule(invalid) is None
        with pytest.raises(PolyUnsupported):
            lower_mhc(invalid, MhcSchedule(True))


@pytest.mark.parametrize("bind,p", [(lower_kc, MlaBmmProblem(1, 16, 192, 512, 192)),
                                    (lower_vc, MlaBmmProblem(1, 16, 512, 256, 512))])
def test_bmm_requires_integer_tile(bind, p):
    with pytest.raises(ValueError):
        bind(p, nc=32.0)


def test_mla_integer_geometry():
    with pytest.raises(ValueError):
        lower_combine(MlaCombineProblem(1.5, 33))
    with pytest.raises(ValueError):
        lower_combine(MlaCombineProblem(1, 33), lane=False)
    p = PmqaProblem(1, 65536, 1024, 65536)
    for args in [(151, 1.5, 4), (151.0, 2, 4), (151, None, True)]:
        with pytest.raises(ValueError):
            lower_pmqa(p, *args)


def test_topk_bound_rows_and_cluster_storage():
    plan = lower_topk_split(PagedTopkProblem(1, 32768, 32768, 0))
    for rows in (True, 2, 65536):
        with pytest.raises(ValueError):
            plan.grid(rows, 4)
    for split in plan.splits:
        cluster = plan.cluster(split)
        assert cluster.grid == (split, 1, 1)
        assert cluster.words == 16384
        assert cluster.smem == 98832 + (4096 if split == 4 else 0)


@pytest.mark.parametrize("manual", [True, False])
def test_contraction_fallback_only_for_candidates(monkeypatch, manual):
    from aic.targets.nvgpu.matmul import dispatch

    monkeypatch.setenv("AIC_TILING_MODE", "manual" if manual else "default")
    monkeypatch.setenv("AIC_TF32", "1")
    monkeypatch.setenv("AIC_TC_TILE", "128,128,32,2,2" if manual else "")
    invalid = MmaSyncSchedule((128, 128, 32, 2, 2), {"stages": 16})
    backup = SimtSchedule((64, 64, 16, 4, 4))
    monkeypatch.setattr(dispatch, "contraction_problem", lambda *args: PRODUCT)
    monkeypatch.setattr(dispatch, "active_plan", lambda: None)
    monkeypatch.setattr(dispatch, "matmul_schedules", lambda *a, **kw: iter((invalid, backup)))
    monkeypatch.setattr(dispatch, "emit_contraction", lambda st, idx, match, plan, *a, **kw: plan.schedule)
    if manual:
        with pytest.raises(PolyUnsupported, match="shared memory"):
            dispatch.compile_contraction(None, 0, {}, "sm_100a", True)
    else:
        assert dispatch.compile_contraction(None, 0, {}, "sm_100a", True) == backup


@pytest.mark.parametrize("schedule", [
    SimtSchedule((0, 128, 32, 4, 4), pad_inputs=True, parts=2),
    SimtSchedule((64, 64, 16, 4, 4), stages=1.5),
    SimtSchedule((64, 64, 16, 4, 4), parts=True),
    MmaSyncSchedule((64, 64, 16, 2, 2.0)),
    MmaSyncSchedule((64, 64, 16, 2, 2), {"k_slices": True}),
])
def test_invalid_geometry_rejected_before_arithmetic(schedule):
    for bind in (lower_schedule, emit_program):
        with pytest.raises(PolyUnsupported):
            bind(PRODUCT, schedule, target=TARGET)


def test_lowering_requires_schedule_to_supply_subtiles():
    from aic.core.codegen.nvgpu.matmul.geometry import CudaGeometry
    from aic.core.codegen.nvgpu.matmul.mma_sync.lowering import lower_geometry as lower_mma
    from aic.core.codegen.nvgpu.matmul.simt.lowering import lower_geometry as lower_simt
    from aic.sched.nvgpu.common.tiling import CudaTiling

    geometry = CudaGeometry(PRODUCT, CudaTiling((64, 64, 16)))
    with pytest.raises(PolyUnsupported, match="thread tile"):
        lower_simt(geometry)
    with pytest.raises(PolyUnsupported, match="warp tile"):
        lower_mma(geometry)


@pytest.mark.parametrize("schedule", [
    SimtSchedule((64, 64, 8, 4, 4), parts=3),
    MmaSyncSchedule((64, 64, 32, 2, 2), parts=3),
    SingleCtaSchedule(128, 4, 1, parts=3),
])
def test_split_k_rejected_before_product(monkeypatch, schedule):
    from aic.core.codegen.nvgpu.matmul.lowering import select_backend

    problem = replace(PRODUCT, k=1536)
    monkeypatch.setattr(select_backend(schedule), "emit", lambda *a, **kw: pytest.fail("premature emission"))
    for bind in (lower_schedule, emit_program):
        with pytest.raises(PolyUnsupported, match="split-K"):
            bind(problem, schedule, target=TARGET)


@pytest.mark.parametrize("opts", [
    {"stages": 2.9}, {"stages": True}, {"multistage": "0"}, {"mbar": 1},
    {"bar_group": 1.5}, {"group_m": 8.1}, {"splitk": True}, {"pad_a": 4.0},
])
def test_mma_options_no_coercion(opts):
    with pytest.raises(PolyUnsupported):
        lower_schedule(PRODUCT, MmaSyncSchedule((64, 64, 32, 2, 2), opts), target=TARGET)


@pytest.mark.parametrize("slices", [0, 2, True, 1.0])
def test_default_simt_cannot_drop_k_slices(slices):
    with pytest.raises(PolyUnsupported):
        lower_schedule(PRODUCT, SimtSchedule((64, 64, 8, 4, 4), k_slices=slices))


def test_fp8_storage_requires_integer_stages():
    from aic.core.codegen.nvgpu.matmul.tcgen05.fp8_lowering import validate_fp8
    from aic.core.codegen.nvgpu.matmul.tcgen05.storage import pair_storage, single_storage
    from aic.sched.nvgpu.sm100.matmul.fp8 import Fp8Schedule

    with pytest.raises(PolyUnsupported):
        validate_fp8(Fp8Schedule(None, (128, 128, 128), 1, 2.5), (1024, 1024, 1024))
    with pytest.raises(PolyUnsupported):
        single_storage(128, 2.5)
    with pytest.raises(PolyUnsupported):
        pair_storage(128, 2.5, False)


def test_hca_combine_specialization_requires_bool():
    from aic.core.codegen.nvgpu.sm100.hca.lowering import lower_combine as combine
    from aic.problems.hca.combine import HcaCombineProblem

    p = HcaCombineProblem(6, 18, 4, 6, 128)
    with pytest.raises(ValueError):
        combine(p, 128, 131072, specialize="0")
    assert not combine(p, 128, 131072, specialize=False).one_row


def test_offline_program_rechecked_before_compilation(monkeypatch):
    from aic.targets.nvgpu.matmul import runtime

    schedule = MmaSyncSchedule((128, 256, 32, 2, 2), {"stages": 4})
    program = emit_program(PRODUCT, schedule)
    monkeypatch.setattr(runtime, "compile_module", lambda *a: pytest.fail("premature compilation"))
    with pytest.raises(PolyUnsupported, match="shared memory"):
        runtime.bind_program(replace(program, product=replace(program.product, smem=TARGET.profile.shared_per_block + 1)), TARGET)
    with pytest.raises(PolyUnsupported, match="tcgen05"):
        runtime.bind_program(emit_program(PRODUCT, SingleCtaSchedule(128, 4, 1)), NvidiaTarget("sm_100"))


def test_mma_environment_parsed_before_binding(monkeypatch):
    monkeypatch.setenv("AIC_TC_STAGES", "3")
    monkeypatch.setenv("AIC_TC_MS", "0")
    tile = (64, 64, 32, 2, 2)
    schedule = MmaSyncSchedule(tile)
    assert schedule.options["stages"] == 3
    assert schedule.options["multistage"] is False
    monkeypatch.setenv("AIC_TC_MS", "bad")
    with pytest.raises(ValueError, match="AIC_TC_MS"):
        MmaSyncSchedule(tile)
    assert MmaSyncSchedule(tile, {"multistage": True}).options["multistage"] is True


def test_workspace_reduction_grid_limit():
    from aic.core.codegen.nvgpu.matmul.lowering import plan_split_reduction

    shape = (2**20, 2**20)
    with pytest.raises(PolyUnsupported, match="grid"):
        plan_split_reduction(shape, 2, shape)
    for parts in (2, 4, 7, 8):
        plan = plan_split_reduction((1024, 1024), parts, (1000, 1000))
        assert plan.grid == (-(-1000000 // (plan.width * plan.threads)), 1, 1)


@pytest.mark.parametrize("group", [-1, 4, 1.0])
def test_mma_barrier_must_reach_a_k_group(group):
    opts = {"stages": 3, "multistage": True, "bar_group": group}
    tile = (64, 64, 32, 2, 2)
    with pytest.raises(PolyUnsupported):
        lower_schedule(PRODUCT, MmaSyncSchedule(tile, opts), target=TARGET)
    for valid in (0, 3):
        schedule = MmaSyncSchedule(tile, dict(opts, bar_group=valid))
        assert lower_schedule(PRODUCT, schedule, target=TARGET)[1].geometry.pipeline.barrier_group == valid


@pytest.mark.parametrize("stages", [None, 1, 2])
def test_simt_preserves_schedule_geometry(stages):
    schedule = SimtSchedule((64, 64, 8, 4, 4), stages=stages, group_m=2, pad_a=4, swap_ab=True,
                            flags=frozenset())
    backend, plan = lower_schedule(PRODUCT, schedule, target=TARGET)
    assert backend.lower(PRODUCT, schedule, target=TARGET) == plan
    assert plan.geometry.distribution.group_m == 2
    assert plan.smem_layout.pad_a == 4
    assert plan.geometry.layout.swap_ab
    assert plan.geometry.pipeline.stages == (stages or 1)


def test_simt_legacy_flags_preserve_selected_padding():
    flags = frozenset({"dbuf", "pada", "permb"})
    schedule = SimtSchedule((64, 64, 8, 4, 4), pad_a=8, flags=flags)
    plan = lower_schedule(PRODUCT, schedule)[1]
    assert plan.geometry.pipeline.stages == 2
    assert plan.smem_layout.pad_a == 8
    assert plan.smem_layout.permute_b
    with pytest.raises(PolyUnsupported, match="pairs"):
        lower_schedule(replace(PRODUCT, k=24), schedule)


@pytest.mark.parametrize("opts", [
    dict(group_m=0), dict(group_m=3), dict(pad_a=-1), dict(odd_row_xor=1), dict(vector_load=True),
    dict(wrap_prefetch=True), dict(async_b=True), dict(fragment_prefetch=True), dict(paired_rows=True),
    dict(stage_a_ahead=1), dict(column_group=2), dict(fma_group=2), dict(parts=2, swap_ab=True),
    dict(vector_reduce=True), dict(peel_tail=True), dict(flags=frozenset({"unknown"})),
])
def test_simt_rejects_unrepresentable_schedule(opts):
    from aic.core.codegen.nvgpu.matmul import simt

    schedule = SimtSchedule((64, 64, 8, 4, 4), **opts)
    for lower in (lower_schedule, simt.lower):
        with pytest.raises(PolyUnsupported):
            lower(PRODUCT, schedule, target=TARGET)


def test_simt_vector_reduction_requires_full_vectors():
    schedule = SimtSchedule((64, 64, 8, 4, 4), parts=4, vector_reduce=True)
    with pytest.raises(PolyUnsupported, match="four aligned"):
        emit_program(replace(PRODUCT, n=1022), schedule)


@pytest.mark.parametrize("opts", [
    dict(mbar=True), dict(multistage=True, stages=2), dict(swizzle=True, pad_a=4),
    dict(swizzle=True, ldmatrix=False), dict(asmcp=True), dict(rtstride=True), dict(uroff=True),
])
def test_mma_rejects_inactive_options(opts):
    schedule = MmaSyncSchedule((64, 64, 32, 2, 2), opts)
    with pytest.raises(PolyUnsupported):
        lower_schedule(replace(PRODUCT, m=1023), schedule, target=TARGET)


@pytest.mark.parametrize("schedule", [
    MmaSyncSchedule((64, 64, 32, 2, 2), fold_zero=1),
    PersistentSchedule(8, 3, full_cycles="0"), PersistentSchedule(8, 3, fast_wait=1),
    SingleCtaSchedule(128, 4, 2, pad_inputs="0"), SingleCtaSchedule(128, 4, 2, fold_zero=0),
])
def test_tensor_core_schedule_requires_boolean_flags(schedule):
    with pytest.raises(PolyUnsupported, match="boolean flags"):
        lower_schedule(PRODUCT, schedule, target=TARGET)


@pytest.mark.parametrize("opts", [
    dict(stages=1, wrap_prefetch=True), dict(stages=2, vector_load=True),
    dict(stages=2, vector_load=True, wrap_prefetch=True, swap_ab=True),
    dict(stages=2, vector_load=True, wrap_prefetch=True),
])
def test_simt_rejects_inactive_prefetch_and_incomplete_vectors(opts):
    schedule = SimtSchedule((64, 64, 8, 4, 4), **opts)
    with pytest.raises(PolyUnsupported):
        lower_schedule(PRODUCT, schedule)


def test_simt_vector_load_checks_geometry_then_binding():
    from types import SimpleNamespace

    schedule = SimtSchedule((64, 64, 8, 8, 4), stages=2, wrap_prefetch=True, vector_load=True)
    backend, plan = lower_schedule(PRODUCT, schedule)
    assert plan.geometry.pipeline.vector_load
    with pytest.raises(PolyUnsupported, match="aligned inputs"):
        backend.emit(plan, "misaligned", arrays=[SimpleNamespace(align=4)] * 3)
    with pytest.raises(PolyUnsupported, match="vector tails"):
        lower_schedule(replace(PRODUCT, m=1023), schedule)


def test_legacy_fp8_register_tile_has_no_staging():
    from aic.core.codegen.nvgpu.matmul.tcgen05.fp8_lowering import validate_fp8
    from aic.sched.nvgpu.sm100.matmul.fp8 import Fp8Schedule

    schedule = Fp8Schedule(None, (16, 16, 64), 0, 0)
    validate_fp8(schedule, (128, 128, 128))
    with pytest.raises(PolyUnsupported):
        validate_fp8(replace(schedule, stages=2), (128, 128, 128))


def test_mma_split_and_staging_require_compatible_product():
    tile = (64, 64, 32, 2, 2)
    with pytest.raises(PolyUnsupported, match="batched"):
        lower_schedule(PRODUCT, MmaSyncSchedule(tile, dict(splitk=2)))
    ragged = replace(PRODUCT, n=1023)
    with pytest.raises(PolyUnsupported, match="aligned"):
        lower_schedule(ragged, MmaSyncSchedule(tile, dict(stages=2)))
    assert not lower_schedule(ragged, MmaSyncSchedule(tile))[1].options.staged


@pytest.mark.parametrize("opts", [
    dict(map2="invalid"), dict(map2=1.0), dict(round_at="invalid"), dict(round_at="mid"),
    dict(rna_mode="invalid"), dict(group_mm=4), dict(distributed_store=True),
])
def test_mma_explicit_options_must_be_implemented(opts):
    from aic.core.codegen.nvgpu.matmul import mma_sync as mma

    schedule = MmaSyncSchedule((64, 64, 32, 2, 2), opts)
    for lower in (lower_schedule, mma.lower):
        with pytest.raises(PolyUnsupported):
            lower(PRODUCT, schedule, target=TARGET)


def test_mma_copy_mapping_is_bound_once():
    opts = dict(map2="b")
    schedule = MmaSyncSchedule((64, 64, 32, 2, 2), opts)
    opts["map2"] = "0"
    plan = lower_schedule(PRODUCT, schedule)[1]
    assert plan.options.map2 == "b"
    with pytest.raises(TypeError):
        schedule.options["map2"] = "1"
    with pytest.raises(PolyUnsupported, match="paired MMA copies"):
        lower_schedule(replace(PRODUCT, m=1023), schedule)


def test_padding_grid_rejected_before_any_kernel(monkeypatch):
    from aic.core.codegen.nvgpu.common.kernel import KernelBuilder

    def forbidden(*args, **kwargs):
        pytest.fail("invalid padding reached kernel construction")

    monkeypatch.setattr(KernelBuilder, "__init__", forbidden)
    schedule = SimtSchedule((64, 64, 8, 4, 4), pad_inputs=True)
    with pytest.raises(PolyUnsupported, match="invalid CUDA grid"):
        emit_program(MatmulProblem(64, 33, 2**31), schedule)


def test_hca_handoff_is_read_only():
    from aic.core.codegen.nvgpu.sm100.hca.lowering import lower_late_core

    partial, combine = lower_late_core(CoreProblem(3, 74752, 18, 37376), 122, 98304, 128)
    for cfg in (partial, combine):
        with pytest.raises(TypeError):
            cfg["TPR"] = 0
        assert cfg["TPR"] == 6


def test_topk_does_not_reselect_policy_after_lowering(monkeypatch):
    from aic.sched.nvgpu.sm100.mla.topk import TopkPolicy

    plan = lower_topk_split(PagedTopkProblem(1, 32768, 32768, 0), 8)
    monkeypatch.setattr(TopkPolicy, "distributed", lambda *args: pytest.fail("policy re-evaluated"))
    assert plan.cluster(8).grid == plan.grid(1, 8)
    with pytest.raises(ValueError):
        plan.cluster(16)


def test_mma_store_policy_is_snapshotted(monkeypatch):
    monkeypatch.setenv("AIC_VEC", "1")
    schedule = MmaSyncSchedule((64, 64, 32, 2, 2))
    expected = emit_program(PRODUCT, schedule).product.text
    monkeypatch.setenv("AIC_VEC", "0")
    assert emit_program(PRODUCT, schedule).product.text == expected
    scalar = MmaSyncSchedule(schedule.tile)
    assert emit_program(PRODUCT, scalar).product.text != expected
    with pytest.raises(PolyUnsupported, match="distributed MMA stores"):
        lower_schedule(PRODUCT, MmaSyncSchedule((64, 32, 64, 1, 1), dict(
            stages=3, multistage=True, k_slices=4, distributed_store=True)))


def test_mma_plan_rejects_invalid_replacements():
    plan = lower_schedule(PRODUCT, MmaSyncSchedule((64, 64, 32, 2, 2)))[1]
    with pytest.raises(PolyUnsupported, match="copy mapping"):
        replace(plan.options, map2="unknown")
    with pytest.raises(PolyUnsupported, match="distributed MMA stores"):
        replace(plan, options=replace(plan.options, distributed_store=True))


def test_simt_plan_freezes_tile_and_flags():
    tile = [64, 64, 8, 4, 4]
    flags = {"pada"}
    schedule = SimtSchedule(tile, flags=flags)
    tile[0] = 128
    flags.clear()
    plan = lower_schedule(PRODUCT, schedule)[1]
    assert plan.schedule.tile == (64, 64, 8, 4, 4)
    assert plan.schedule.flags == frozenset({"pada"})
    assert plan.smem_layout.pad_a == 4
    with pytest.raises(TypeError):
        plan.geometry.tiling.block[0] = 128
    with pytest.raises(TypeError):
        plan.geometry.tiling.thread[1] = 8
    assert plan.geometry.grid == (16, 16, 1)


def test_direct_tiling_snapshots_nested_dimensions():
    from aic.sched.nvgpu.common.tiling import CudaTiling, MmaConfig

    block, warp, cluster = [64, 64, 32], [32, 32], [1, 1, 1]
    shape = [16, 8, 8]
    tile = CudaTiling(block, warp=warp, cluster_shape=cluster)
    mma = MmaConfig(shape)
    block[0] = warp[0] = cluster[0] = shape[0] = 0
    assert tile.block == (64, 64, 32) and tile.warp == (32, 32)
    assert tile.cluster_shape == (1, 1, 1) and mma.shape == (16, 8, 8)


@pytest.mark.parametrize("opts", [
    dict(group_m=0), dict(stages=0), dict(stages=3, group_m=4), dict(group_m=8),
    dict(k_slices=1), dict(splitk=1), dict(persistent=False), dict(multistage=True),
    dict(mbar=False), dict(frag_pipe=False), dict(bar_group=0),
])
def test_mma_direct_geometry_rejects_duplicate_sources(opts):
    from aic.core.codegen.nvgpu.matmul.mma_sync.lowering import lower_geometry

    geometry = lower_schedule(PRODUCT, MmaSyncSchedule((64, 64, 32, 2, 2)))[1].geometry
    with pytest.raises(PolyUnsupported):
        lower_geometry(geometry, opts=opts)


def test_mma_direct_geometry_preserves_resolved_strategy():
    from aic.core.codegen.nvgpu.matmul.mma_sync.lowering import lower_geometry

    tile = [64, 64, 32, 2, 2]
    opts = dict(stages=3, group_m=4, multistage=True, swizzle=False, pad_a=8)
    schedule = MmaSyncSchedule(tile, opts)
    tile.clear()
    selected = lower_schedule(PRODUCT, schedule)[1]
    assert schedule.tile == (64, 64, 32, 2, 2)
    direct = lower_geometry(selected.geometry, opts=dict(swizzle=False, pad_a=8))
    assert direct == replace(selected, schedule=None)
    assert direct.geometry.distribution.group_m == 4
    assert direct.geometry.pipeline.stages == 3


@pytest.mark.parametrize("opts", [
    dict(debug_clock=True), dict(debug_no_copy=True, stages=1),
    dict(debug_no_copy=True, stages=3, multistage=True),
    dict(debug_no_zfill=True, stages=1), dict(debug_no_zfill=True, map2="b"),
])
def test_mma_rejects_incompatible_debug_modes(opts):
    from aic.core.codegen.nvgpu.matmul.mma_sync.lowering import lower_geometry

    tile = (64, 64, 32, 2, 2)
    debug = {k: v for k, v in opts.items() if k.startswith("debug_")}
    regular = {k: v for k, v in opts.items() if k not in debug}
    with pytest.raises(PolyUnsupported, match="debug_"):
        lower_schedule(PRODUCT, MmaSyncSchedule(tile, opts))
    plan = lower_schedule(PRODUCT, MmaSyncSchedule(tile, regular))[1]
    with pytest.raises(PolyUnsupported, match="debug_"):
        lower_geometry(plan.geometry, opts={**debug, "map2": plan.options.map2})


@pytest.mark.parametrize("flag,opts", [
    ("debug_clock", dict(stages=3, multistage=True)), ("debug_no_copy", {}), ("debug_no_zfill", {}),
])
def test_mma_supported_debug_modes_change_ir(flag, opts):
    tile = (64, 64, 32, 2, 2)
    baseline = emit_program(PRODUCT, MmaSyncSchedule(tile, opts)).product
    debug = emit_program(PRODUCT, MmaSyncSchedule(tile, {**opts, flag: True})).product
    assert debug.text != baseline.text


@pytest.mark.parametrize("suffix,field", [
    ("CLOCK", "debug_clock"), ("NOZFILL", "debug_no_zfill"), ("NOCOPY", "debug_no_copy"),
])
def test_mma_debug_env_boolean_snapshot(monkeypatch, suffix, field):
    tile = (64, 64, 32, 2, 2)
    key = "AIC_DBG_" + suffix
    monkeypatch.setenv(key, "0")
    schedule = MmaSyncSchedule(tile)
    monkeypatch.setenv(key, "1")
    assert schedule.options[field] is False
    assert MmaSyncSchedule(tile).options[field] is True
    monkeypatch.setenv(key, "false")
    with pytest.raises(ValueError, match=key):
        MmaSyncSchedule(tile)
    assert MmaSyncSchedule(tile, {field: False}).options[field] is False


@pytest.mark.parametrize("shape,options,flag", [
    ((3, 64, 128), dict(stages=3, multistage=True), "debug_clock"),
    ((63, 64, 128), {}, "debug_no_zfill"),
    ((64, 64, 128), dict(stages=3, multistage=True, asmcp=True), "debug_no_zfill"),
])
def test_mma_debug_requires_safe_geometry(shape, options, flag):
    schedule = MmaSyncSchedule((64, 64, 32, 2, 2), {**options, flag: True})
    with pytest.raises(PolyUnsupported, match=flag):
        lower_schedule(MatmulProblem(*shape), schedule)


def test_direct_geometry_rejects_non_integer_dimensions():
    from aic.sched.matmul import Pipeline, WorkDistribution
    from aic.sched.nvgpu.common.tiling import CudaTiling

    with pytest.raises(PolyUnsupported):
        Pipeline(stages=2.0)
    with pytest.raises(PolyUnsupported):
        WorkDistribution(group_m=True)
    with pytest.raises(PolyUnsupported):
        CudaTiling([64, 64, 8], thread=[4, 4.0])


@pytest.mark.parametrize("parts,peel", [(7, False), (7, True), (8, True)])
def test_simt_partition_staging_precedes_all_kernels(monkeypatch, parts, peel):
    from aic.core.codegen.nvgpu.common.kernel import KernelBuilder

    problem = MatmulProblem(1000, 1025, 1025) if peel else MatmulProblem(1000, 1000, 1000)
    schedule = SimtSchedule((32, 128, 16, 16, 4), stages=2, parts=parts, pad_inputs=True, peel_tail=peel)
    valid = replace(schedule, wrap_prefetch=True, vector_load=True)
    program = emit_program(problem, valid)
    assert program.product.grid[2] == parts
    assert program.reduction and program.padding.pack

    def forbidden(*args, **kwargs):
        pytest.fail("invalid partition reached kernel construction")

    monkeypatch.setattr(KernelBuilder, "__init__", forbidden)
    with pytest.raises(PolyUnsupported, match="vector loads"):
        emit_program(problem, schedule)
    with pytest.raises(PolyUnsupported, match="zero-initialized"):
        emit_program(problem, valid, accumulate=True)


@pytest.mark.parametrize("schedule", [
    SimtSchedule((64, 64, 8, 4, 4), parts=2), MmaSyncSchedule((64, 64, 32, 2, 2), parts=2),
])
def test_direct_product_checks_lowered_partitions(schedule):
    backend, plan = lower_schedule(PRODUCT, schedule)
    for count in (1, 7, 2.0):
        with pytest.raises(PolyUnsupported, match="plane count"):
            backend.emit(plan, "mismatch", partial_count=count)
    with pytest.raises(PolyUnsupported, match="workspace buffers"):
        backend.emit(plan, "missing", partial_count=2)


def test_inline_copies_respect_explicit_stride_policy(monkeypatch):
    from aic.core.codegen.nvgpu.matmul.mma_sync.lowering import lower_geometry

    tile = (64, 64, 32, 2, 2)
    opts = dict(stages=3, multistage=True, asmcp=True)
    monkeypatch.delenv("AIC_TC_RTSTRIDE", raising=False)
    inferred = MmaSyncSchedule(tile, opts)
    plan = lower_schedule(PRODUCT, inferred)[1]
    assert plan.options.runtime_strides
    assert lower_geometry(plan.geometry, opts=dict(asmcp=True)).options.runtime_strides
    monkeypatch.setenv("AIC_TC_RTSTRIDE", "0")
    explicit = MmaSyncSchedule(tile, dict(opts, rtstride=True))
    product = emit_program(PRODUCT, inferred).product
    assert product.scalars == (PRODUCT.k, PRODUCT.n)
    assert product == emit_program(PRODUCT, explicit).product
    with pytest.raises(PolyUnsupported, match="runtime strides"):
        lower_schedule(PRODUCT, MmaSyncSchedule(tile, opts))
    with pytest.raises(PolyUnsupported, match="runtime strides"):
        lower_geometry(plan.geometry, opts=dict(asmcp=True, rtstride=False))
    with pytest.raises(PolyUnsupported, match="runtime strides"):
        replace(plan.options, runtime_strides=False)


@pytest.mark.parametrize("opts", [
    dict(stages=3, multistage=True, asmcp=True, rtstride=False),
    dict(stages=3, multistage=True, frag_pipe=True), dict(stages=3, multistage=True, mbar=True, frag_pipe=True),
    dict(stages=1, rtstride=True), dict(stages=0, uroff=True), dict(rtstride=True, uroff=True),
    dict(rtstride=True, map2=1), dict(uroff=True, map2="1"), dict(uroff=True, debug_no_zfill=True),
    dict(rtstride=True, debug_no_zfill=True), dict(stages=3, multistage=True, asmcp=True, uroff=True),
    dict(stages=1, rna=False), dict(stages=1, rna_mode="int"), dict(rna=False, rna_mode="mix"),
    dict(stages=3, multistage=True, rna=False, round_at="mid"), dict(pad_a=1), dict(pad_b=2),
])
def test_conflicting_mma_options_fail_before_emission(monkeypatch, opts):
    from aic.core.codegen.nvgpu.common.kernel import KernelBuilder

    def forbidden(*args, **kwargs):
        pytest.fail("conflicting MMA options reached kernel construction")

    monkeypatch.setattr(KernelBuilder, "__init__", forbidden)
    with pytest.raises(PolyUnsupported):
        emit_program(PRODUCT, MmaSyncSchedule((64, 64, 32, 2, 2), opts))


@pytest.mark.parametrize("opts", [dict(rtstride=True), dict(uroff=True), dict(rna_mode="imad"), dict(rna_mode="mix")])
def test_mma_grid_plane_dependent_options(opts):
    schedule = MmaSyncSchedule((64, 64, 32, 2, 2), opts)
    backend, plan = lower_schedule(PRODUCT, schedule)
    with pytest.raises(PolyUnsupported, match="batch"):
        backend.emit(plan, "wrong_batch", batch=2)
    with pytest.raises(PolyUnsupported, match="single grid plane"):
        lower_schedule(PRODUCT, schedule, batch=2)
    with pytest.raises(PolyUnsupported, match="single grid plane"):
        lower_schedule(PRODUCT, replace(schedule, parts=2))
    with pytest.raises(PolyUnsupported, match="single grid plane"):
        lower_schedule(PRODUCT, replace(schedule, options=dict(opts, splitk=2)), batch=1)


@pytest.mark.parametrize("stages", [1, 2])
def test_ordinary_mma_prefetch_changes_fragment_order(stages):
    tile = (64, 64, 32, 2, 2)
    baseline = emit_program(PRODUCT, MmaSyncSchedule(tile, dict(stages=stages))).product
    piped = emit_program(PRODUCT, MmaSyncSchedule(tile, dict(stages=stages, frag_pipe=True))).product
    assert baseline.text != piped.text
    with pytest.raises(PolyUnsupported, match="two MMA steps"):
        lower_schedule(PRODUCT, MmaSyncSchedule((64, 64, 8, 2, 2), dict(stages=1, frag_pipe=True)))


def test_explicit_mma_ir_prefetch_and_truncation():
    from aic.sched.ir import matmul_tc
    from aic.sched.lower import Plan

    prog = matmul_tc(round="trunc")
    plan = lower_schedule(PRODUCT, Plan(prog).schedule(PRODUCT))[1]
    assert not plan.options.rna and plan.options.round_at == "load"
    next(attrs for op, attrs in prog.ops if op == "instr")["pipe"] = 1
    with pytest.raises(PolyUnsupported, match="fragment prefetch"):
        lower_schedule(PRODUCT, Plan(prog).schedule(PRODUCT))


def test_early_mma_wait_protects_stage_reuse():
    def barriers(group):
        opts = dict(stages=3, multistage=True, bar_group=group)
        product = emit_program(PRODUCT, MmaSyncSchedule((64, 64, 32, 2, 2), opts)).product
        return product.text.count("gpu.barrier")

    assert barriers(0) == barriers(3) + 1


def test_mbarrier_requires_a_release_step_and_sizes_clock_ring():
    opts = dict(stages=9, multistage=True, mbar=True, debug_clock=True)
    with pytest.raises(PolyUnsupported, match="two MMA steps"):
        lower_schedule(PRODUCT, MmaSyncSchedule((64, 64, 8, 2, 2), dict(opts, swizzle=False)))
    product = emit_program(PRODUCT, MmaSyncSchedule((64, 64, 16, 2, 2), opts)).product
    assert "memref<9xi64" in product.text


def test_mma_b_only_mapping_does_not_require_paired_a():
    tile = (16, 64, 16, 1, 2)
    assert emit_program(PRODUCT, MmaSyncSchedule(tile, dict(map2="b"))).product
    with pytest.raises(PolyUnsupported, match="paired MMA copies"):
        lower_schedule(PRODUCT, MmaSyncSchedule(tile, dict(map2="1")))


def test_partitioned_mma_checks_dense_workspace_extents():
    from aic.core.linalg import Array

    schedule = MmaSyncSchedule((64, 64, 32, 2, 2), parts=2)
    backend, plan = lower_schedule(PRODUCT, schedule)
    arrays = [Array(key, list(shape)) for key, shape in zip("ABC", PRODUCT.buffer_shapes)]
    with pytest.raises(PolyUnsupported, match="workspace layout"):
        backend.emit(plan, "short", arrays=arrays, partial_count=2)
    arrays[2].shape[0] *= 2
    arrays[0].shape[1] //= 2
    with pytest.raises(PolyUnsupported, match="A extent"):
        backend.emit(plan, "bad_stride", arrays=arrays, partial_count=2)


def test_direct_binding_rejects_foreign_pipeline_options():
    from aic.core.codegen.nvgpu.matmul.mma_sync.lowering import lower_geometry as bind_mma
    from aic.core.codegen.nvgpu.matmul.simt.lowering import lower_geometry as bind_simt

    simt = lower_schedule(PRODUCT, SimtSchedule((64, 64, 8, 4, 4)))[1].geometry
    mma = lower_schedule(PRODUCT, MmaSyncSchedule((64, 64, 32, 2, 2)))[1].geometry
    with pytest.raises(PolyUnsupported, match="pipeline family"):
        bind_simt(replace(simt, pipeline=mma.pipeline))
    with pytest.raises(PolyUnsupported, match="pipeline family"):
        bind_mma(replace(mma, pipeline=simt.pipeline))


def test_mma_loop_and_inline_byte_offset_bounds():
    tile = (64, 64, 32, 2, 2)
    opts = dict(stages=3, multistage=True)
    with pytest.raises(PolyUnsupported, match="32-bit K"):
        lower_schedule(replace(PRODUCT, k=2**31 - 4), MmaSyncSchedule(tile, opts))

    inline = MmaSyncSchedule(tile, dict(opts, asmcp=True))
    for axis, rows in (("k", 48), ("n", 24)):
        # Last per-lane copy starts 48 A rows or 24 B rows after its base.
        stride = (2**31 - 1) // (4 * rows) // 64 * 64
        lower_schedule(replace(PRODUCT, **{axis: stride}), inline)
        with pytest.raises(PolyUnsupported, match="32-bit byte offset"):
            lower_schedule(replace(PRODUCT, **{axis: stride + 64}), inline)


def test_split_reduction_snapshots_both_shapes():
    from aic.core.codegen.nvgpu.matmul.lowering import plan_split_reduction

    workspace, output = [2, 512], [1, 512]
    plan = plan_split_reduction(workspace, 2, output)
    workspace[0] = 1
    output[1] = 1024
    assert plan.shape == (2, 512)
    assert plan.output_shape == (1, 512)
    assert plan.grid == (1, 1, 1) and plan.width == 2


@pytest.mark.parametrize("shape", [(True, 256), (1, 256.), (0, 256), (1,), (1, 2, 3), None])
def test_matmul_auxiliary_shapes_are_positive_integer_pairs(shape):
    from aic.core.codegen.nvgpu.matmul.common.padding import RowCopyPlan
    from aic.core.codegen.nvgpu.matmul.lowering import plan_split_reduction

    for src, dst in ((shape, (1, 256)), ((1, 256), shape)):
        with pytest.raises(PolyUnsupported):
            plan_split_reduction(src, 2, dst)
        with pytest.raises(PolyUnsupported):
            RowCopyPlan.lower([(src, dst)])


@pytest.mark.parametrize("flag", ["0", 0, 1, None])
def test_matmul_auxiliary_flags_are_boolean(flag):
    from aic.core.codegen.nvgpu.matmul.common.padding import PaddingPlan, RowCopyPlan
    from aic.core.codegen.nvgpu.matmul.lowering import plan_split_reduction

    shape = (1, 256)
    with pytest.raises(PolyUnsupported):
        plan_split_reduction(shape, 2, shape, vector_reduce=flag)
    with pytest.raises(PolyUnsupported):
        RowCopyPlan.lower([(shape, shape)], peel_tail=flag)
    with pytest.raises(PolyUnsupported):
        PaddingPlan.lower(PRODUCT, PRODUCT, reduce=flag)
    with pytest.raises(PolyUnsupported):
        PaddingPlan.lower(PRODUCT, PRODUCT, peel_tail=flag)


def test_row_copy_snapshots_nested_layout():
    from aic.core.codegen.nvgpu.matmul.common.padding import RowCopyPlan

    src, dst = [3, 8], [3, 16]
    copies = [[src, dst]]
    plan = RowCopyPlan.lower(copies)
    src[1] = 32
    dst[0] = 300
    copies[0].reverse()
    copies.clear()
    assert plan.copies == (((3, 8), (3, 16)),)
    assert plan.grid == (3, 1, 1)


@pytest.mark.parametrize("copies,peel", [
    ([], False), ([((1, 1),)], False), ([((1, 1), (1, 1))] * 3, False),
    ([((3, 9), (4, 8))] * 2, True), ([((3, 8), (4, 8))], True), ([((3, 9), (3, 8))], True),
])
def test_row_copy_rejects_unsupported_buffers(copies, peel):
    from aic.core.codegen.nvgpu.matmul.common.padding import RowCopyPlan

    with pytest.raises(PolyUnsupported):
        RowCopyPlan.lower(copies, peel_tail=peel)
