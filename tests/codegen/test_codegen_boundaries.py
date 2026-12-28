"""Regression tests for plan consumption and the compiler/launch boundary."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from aic.targets.nvgpu import runtime as rt
from aic.core.codegen.nvgpu.attention.lowering import lower_attention
from aic.targets.nvgpu.attention.runtime import AttentionRuntime
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder, module
from aic.targets.nvgpu.matmul import dispatch
from aic.core.codegen.nvgpu.matmul import compiler, simt, mma_sync
from aic.targets.nvgpu.matmul import runtime
from aic.core.codegen.nvgpu.matmul.mma_sync import fp8 as warp_fp8
from aic.core.codegen.nvgpu.matmul.tcgen05 import persistent, fp8
from aic.core.codegen.nvgpu.reduction import poly
from aic.core.dtypes import bfloat16
from aic.targets.nvgpu.program import GpuProgram
from aic.targets.nvgpu.sm100 import fp8_mma, oneshot, down, tc100_tma, tc100
from aic.targets.nvgpu.sm100.mla import metadata_binding
from aic.importer import import_fx
from aic.core.linalg import Array
from aic.core.errors import PolyUnsupported
from aic.problems.attention import AttentionProblem
from aic.problems.communication.oneshot_ar import OneShotProblem
from aic.problems.matmul import MatmulProblem
from aic.problems.mla.meta import MetaProblem
from aic.sched.nvgpu.common.schedule import SimtSchedule, MmaSyncSchedule, PersistentSchedule
from aic.sched.nvgpu.target import NvidiaTarget


TARGET = NvidiaTarget("sm_100a")
SIMT = SimtSchedule((64, 64, 8, 4, 4), stages=1)
PRODUCT = MatmulProblem(128, 128, 128)
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def test_register_limit_preserves_launch_attributes(monkeypatch):
    monkeypatch.setenv("AIC_MAXREG", "96")
    ptx = rt.compile_to_ptx(module([KernelBuilder().func("pair", cluster=(2, 1, 1), max_threads=128),
                                    KernelBuilder().func("plain")]))
    assert ptx.count(".maxnreg 96") == 2
    assert ptx.count(".reqnctapercluster 2, 1, 1") == ptx.count(".maxntid 128") == 1
    with pytest.raises(ValueError):
        rt.compile_to_ptx(module([KernelBuilder().func("conflict", max_registers=128)]))


def test_fp8_pair_cluster(monkeypatch):
    monkeypatch.setenv("AIC_MAXREG", "96")
    monkeypatch.setattr(rt, "PtxModule", Mock())
    monkeypatch.setattr(rt, "Launcher", Mock())
    ptx = tc100_tma.Tc100Gemm2(256, 128, 512, 128, 3, 1, "block").ptx
    for directive in (".reqnctapercluster 2, 1, 1", ".maxntid 256", ".maxnreg 96"):
        assert ptx.count(directive) == 1


@pytest.mark.parametrize("owner,build,args", [
    (fp8, tc100.Tc100Gemm, (0, 256, 128)),
    (warp_fp8, fp8_mma.Fp8MmaGemm, (0, 16, 64)),
    (persistent, tc100_tma.Tc100Gemm2, (256, 32, 512, 128, 3, 1, "block")),
    (persistent, tc100_tma.Tc100Gemm2, (256, 128, 512, 128, 3, 1, "wrong")),
])
def test_fp8_rejects_before_builder(monkeypatch, owner, build, args):
    monkeypatch.setattr(owner, "KernelBuilder", Mock(side_effect=AssertionError("entered Builder")))
    with pytest.raises(PolyUnsupported):
        build(*args)


@pytest.mark.parametrize("problem,schedule,owner", [
    (PRODUCT, SIMT, simt.gemm),
    (PRODUCT, MmaSyncSchedule((128, 128, 32, 2, 2), {"stages": 3}), mma_sync.gemm),
    (MatmulProblem(256, 128, 512), PersistentSchedule(1, 3, block_n=128), persistent),
])
@pytest.mark.parametrize("bad", ["shape", "dtype", "strides", "count"])
def test_product_views(monkeypatch, problem, schedule, owner, bad):
    backend, plan = compiler.lower_schedule(problem, schedule, target=TARGET)
    arrays = [Array(k, list(shape)) for k, shape in zip("ABC", problem.buffer_shapes, strict=True)]
    if bad == "count":
        arrays.pop()
    else:
        setattr(arrays[1], bad, {"shape": [1, 1], "dtype": "f16", "strides": [1]}[bad])
    monkeypatch.setattr(owner, "KernelBuilder", Mock(side_effect=AssertionError("entered Builder")))
    with pytest.raises(PolyUnsupported):
        backend.emit(plan, "invalid", arrays=arrays)


def test_metadata_variant_must_match_problem(monkeypatch):
    monkeypatch.setattr(metadata_binding, "load_kernels", Mock(side_effect=AssertionError("compiled")))
    for variant in [(128, 128, False, False), (32, 128, False, True), (32, 128, 0, False)]:
        with pytest.raises(ValueError):
            metadata_binding.bind_metadata(problem=MetaProblem(1, 1, 32, 128), variant=variant,
                                            device=0, modules={}, scalars=(1, 1, 1, 128, 128))


def test_communication_preflight(monkeypatch):
    monkeypatch.setattr(oneshot, "emit_oneshot", Mock(side_effect=AssertionError("emitted")))
    monkeypatch.setattr(down, "emit_projection", Mock(side_effect=AssertionError("emitted")))
    with pytest.raises(ValueError):
        oneshot.bind_oneshot(problem=OneShotProblem(1, 4096, 4), capacity=1, targets=(-16, 32, 48, 64), local=80)
    with pytest.raises(ValueError):
        down.bind_projection(down.DownAllReduceProblem(1))


@pytest.mark.parametrize("peel", [False, True])
def test_split_symbols_checked_before_emission(monkeypatch, peel):
    problem = MatmulProblem(1000, 1025, 1025) if peel else MatmulProblem(1000, 1000, 1000)
    schedule = SimtSchedule((32, 128, 16, 16, 4), stages=2, parts=7, pad_inputs=True,
                            peel_tail=peel, wrap_prefetch=True, vector_load=True)
    monkeypatch.setattr(KernelBuilder, "__init__", Mock(side_effect=AssertionError("built kernel")))
    for symbol in ("mm", "mm_pack"):
        with pytest.raises(PolyUnsupported, match="duplicate GEMM kernel symbol"):
            compiler.emit_program(problem, schedule, name="mm", reduction_name=symbol, target=TARGET)


def test_only_emitted_gemm_symbols_must_be_distinct():
    assert compiler.emit_program(PRODUCT, SIMT, name="mm", reduction_name="mm").reduction is None
    split = replace(SIMT, parts=2)
    with pytest.raises(PolyUnsupported, match="duplicate GEMM kernel symbol"):
        compiler.emit_program(PRODUCT, split, name="mm", reduction_name="mm")
    assert compiler.emit_program(PRODUCT, split, name="mm", reduction_name="mm_pack").reduction


@cuda
def test_custom_symbols_and_runtime_guards(monkeypatch):
    for schedule in (SIMT, replace(SIMT, parts=2)):
        prog = compiler.emit_program(PRODUCT, schedule, name="custom", reduction_name="final_sum", target=TARGET)
        run = runtime.bind_program(prog, TARGET)
        a = torch.ones(128, 128, device="cuda")
        torch.testing.assert_close(run(a, a)[0], a @ a)
    launch = Mock()
    monkeypatch.setattr(runtime, "Launcher", Mock(return_value=launch))
    run = runtime.bind_program(compiler.emit_program(PRODUCT, SIMT, target=TARGET), TARGET)
    for bad in [a[:1], a.half(), a.T, a.cpu()]:
        with pytest.raises(ValueError):
            run(bad, a)
    launch.assert_not_called()


@cuda
def test_invalid_runtime_tensors_never_launch():
    x = torch.randn(7, 1024, device="cuda")
    _, plan = lower_attention(AttentionProblem(1, 16, 1024, bfloat16, 0.125, 0, 1, "textbook"), TARGET.chip)
    attn = AttentionRuntime(plan, None, None)
    launch = Mock()
    attn.devices[x.device] = (launch, launch)
    prog = GpuProgram(*import_fx(make_fx(lambda a: a + 1)(x), (x,), strided=True))
    prog._plan()
    prog.launchers = [launch]
    for fn in (lambda: attn(x, x), lambda: prog(x[:1]), lambda: prog(x.half()),
               lambda: prog(x, out=[x[:1]]), lambda: prog(x, out=[x]), lambda: prog(x, x)):
        with pytest.raises(ValueError):
            fn()
    launch.assert_not_called()


@cuda
@pytest.mark.parametrize("env,owner,attr", [("AIC_VEC", dispatch, "emit_contraction"),
                                           ("AIC_FAST_MATH", poly, "emit_kernel")])
def test_frozen_emission(monkeypatch, env, owner, attr):
    monkeypatch.setenv("AIC_TF32", "0")
    monkeypatch.setenv("AIC_EPILOGUE", "1")
    original = getattr(owner, attr)
    observed = []

    def record(*args, **kwargs):
        observed.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, attr, record)
    a = torch.randn(128, 128, device="cuda")
    vector = env == "AIC_VEC"
    args = (a, a.clone(), a.clone()) if vector else (a,)
    graph = make_fx(lambda x, y, z: x @ y + z)(*args) if vector else make_fx(lambda x: (x*x).sum(-1))(a)
    text, shapes = import_fx(graph, args, strided=True)
    results = []
    for value in ("0", "1"):
        monkeypatch.setenv(env, value)
        observed.clear()
        GpuProgram(text, shapes)
        (pos, kw), = observed
        def emit():
            spec = original(*pos, **kw)
            return next(v for v in vars(spec).values() if isinstance(v, str) and "gpu.func" in v)
        initial = emit()
        monkeypatch.setenv(env, "1" if value == "0" else "0")
        assert emit() == initial
        results.append(initial)
    assert results[0] != results[1]


@pytest.mark.parametrize("blocks", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("limit", [None, 96])
def test_cluster_attributes(monkeypatch, blocks, limit):
    monkeypatch.delenv("AIC_MAXREG", raising=False)
    if limit:
        monkeypatch.setenv("AIC_MAXREG", str(limit))
    ptx = rt.kernels_ptx(KernelBuilder().func("clustered", cluster=(blocks, 1, 1), max_threads=256))
    assert ptx.count(f".reqnctapercluster {blocks}, 1, 1") == 1
    assert ptx.count(".maxntid 256") == 1
    assert ptx.count(".maxnreg 96") == int(limit is not None)


def test_peer_geometry():
    from aic.targets.nvgpu.common.collective import check_peer_addresses

    slot = 8192
    bases = tuple(i * 8 * slot for i in range(1, 5))
    for rank, base in enumerate(bases):
        targets = tuple(b + rank * slot for b in bases)
        check_peer_addresses(4, slot, (*targets, base))
        for bad in (True, -16, 1.0, 2**64 - 16, targets[2], targets[2] + 16):
            with pytest.raises(ValueError):
                check_peer_addresses(4, slot, (bad, *targets[1:], base))
        with pytest.raises(ValueError):
            check_peer_addresses(4, slot, (*targets, base + 16))


def test_push_vector_count_comes_only_from_plan():
    from aic.core.codegen.nvgpu.sm100.communication import agpush, bcast, lowering
    from aic.core.dtypes import int32
    from aic.problems.communication.agpush import PushProblem

    for broadcast, dtype, elements, emit in ((True, int32, 4, bcast.gen_bcast_kernel),
                                             (False, bfloat16, 8, agpush.gen_agpush_kernel)):
        plan = lowering.lower_agpush(PushProblem(4, elements, dtype), counters=1, slot_bytes=16, broadcast=broadcast)
        assert plan.vectors == 1
        assert emit(plan)[1]
        with pytest.raises(TypeError):
            emit(plan, vectors=2)


def test_strided_product_layout():
    backend, plan = compiler.lower_schedule(PRODUCT, SIMT, target=TARGET)
    a, b, c = [Array(k, [128, 128]) for k in "ABC"]
    a.strides = [1, 130]
    c.strides = [136, 1]
    assert backend.emit(plan, "views", arrays=[a, b, c]).text
    c.strides = [1, 1]
    with pytest.raises(PolyUnsupported, match="overlapping"):
        backend.emit(plan, "invalid", arrays=[a, b, c])


@cuda
@pytest.mark.parametrize("schedule,shape", [(PersistentSchedule(1, 3, block_n=128), (256, 128, 512)),
                                            (SimtSchedule((64, 64, 8, 4, 4), stages=1, pad_inputs=True), (125, 126, 127))])
def test_named_auxiliary_kernels(schedule, shape):
    m, n, k = shape
    p = compiler.emit_program(MatmulProblem(*shape), schedule, name="aux_product", target=TARGET)
    run = runtime.bind_program(p, TARGET)
    a = torch.ones((m, k), device="cuda")
    b = torch.ones((k, n), device="cuda")
    torch.testing.assert_close(run(a, b)[0], a @ b)


@cuda
@pytest.mark.parametrize("build", [tc100.Tc100Gemm, tc100_tma.Tc100Gemm2, fp8_mma.Fp8MmaGemm])
def test_fp8_rejects_invalid_buffers_before_launch(build):
    g = build(256, 256, 512, scaled="row")
    g.launcher = Mock()
    a = torch.ones((256, 512), dtype=torch.float8_e4m3fn, device="cuda")
    s = torch.ones(256, device="cuda")
    alias = torch.from_dlpack(a.view(torch.uint8)).view(torch.bfloat16)
    with pytest.raises(ValueError, match="aliased"):
        g(a, a, s, s, alias)
    for args in [(a[:1], a, s, s), (a, a, s[:1], s), (a, a, s, None),
                 (a, a, s, s, s), (a, a, s, s, a.view(torch.bfloat16)), (a, a.T, s, s)]:
        with pytest.raises(ValueError):
            g(*args)
    g.launcher.assert_not_called()


@pytest.mark.parametrize("option", [dict(world=True), dict(world=9), dict(pdl=1), dict(maxnreg=256),
                                    dict(sinkhorn=0), dict(quant=1), dict(comb_logits=0)])
def test_mhc_standalone_preflight(monkeypatch, option):
    from aic.core.codegen.nvgpu.sm100.mhc import ar
    from aic.targets.nvgpu.sm100.mhc import gen_step_2b

    monkeypatch.setattr(ar, "_Builder", Mock(side_effect=AssertionError("entered Builder")))
    with pytest.raises((ValueError, PolyUnsupported)):
        gen_step_2b(**option)


def test_late_core_requires_postmix_plan(monkeypatch):
    from aic.core.codegen.nvgpu.sm100.hca import core

    monkeypatch.setattr(core, "KernelBuilder", Mock(side_effect=AssertionError("entered Builder")))
    with pytest.raises(ValueError):
        core.gen_core_kernel({}, {}, late_skip=True)


def test_standalone_accumulate_needs_initial_output(monkeypatch):
    monkeypatch.setattr(KernelBuilder, "__init__", Mock(side_effect=AssertionError("built kernel")))
    with pytest.raises(PolyUnsupported, match="zero-initialized"):
        compiler.emit_program(PRODUCT, SIMT, accumulate=True, target=TARGET)


@pytest.mark.parametrize("parts", [1, 2])
def test_product_rejects_shared_root_before_builder(monkeypatch, parts):
    problem = replace(PRODUCT, k=128 * parts)
    backend, plan = compiler.lower_schedule(problem, replace(SIMT, parts=parts), target=TARGET)
    base = Array("base", [parts * 128 * 128])
    a = Array("a", [128, problem.k], alias_of=Array("view", [problem.k, 128], alias_of=base))
    b = Array("b", [problem.k, 128])
    c = Array("c", [parts * 128, 128], alias_of=base)
    monkeypatch.setattr(KernelBuilder, "__init__", Mock(side_effect=AssertionError("built kernel")))
    with pytest.raises(PolyUnsupported, match="overwrite"):
        backend.emit(plan, "bad", arrays=[a, b, c], partial_count=parts)


@cuda
def test_external_output_address_ranges():
    buf = torch.empty(3 * 1024, device="cuda")
    x = buf[:1024]
    prog = GpuProgram(*import_fx(make_fx(lambda a: a + 1)(x), (x,), strided=True))
    prog._plan()
    launch = Mock()
    prog.launchers = [launch]
    for offset in (0, 512):
        out = torch.from_dlpack(buf[offset:offset + 1024])
        with pytest.raises(ValueError, match="aliased"):
            prog(x, out=[out])
    launch.assert_not_called()
    prog(x, out=[buf[1024:2048]])
    launch.assert_called_once()


def test_split_epilogue_rejects_aliased_extra(monkeypatch):
    extra = Array("extra", [128, 128])
    epilogue = SimpleNamespace(output=Array("out", [128, 128], alias_of=extra), extras=(extra,))
    monkeypatch.setattr(KernelBuilder, "__init__", Mock(side_effect=AssertionError("built kernel")))
    with pytest.raises(PolyUnsupported, match="overwrite"):
        compiler.emit_program(PRODUCT, replace(SIMT, parts=2), epilogue=epilogue, target=TARGET)


def test_external_output_strided_byte_span():
    from aic.targets.nvgpu.common.memory import overlaps_any

    buf = torch.empty(32, dtype=torch.int32)
    inputs = [buf[2:16:3]]
    assert overlaps_any(buf[14:15].view(torch.uint8), inputs)
    assert not overlaps_any(buf[15:], inputs)
    assert not overlaps_any(buf[:2], inputs)
    assert not overlaps_any(buf[5:5], inputs)


@pytest.mark.parametrize("schedule", [
    SIMT, replace(SIMT, parts=2), MmaSyncSchedule((64, 64, 32, 2, 2)),
    MmaSyncSchedule((64, 64, 32, 2, 2), parts=2), PersistentSchedule(1, 3, block_n=128),
])
@pytest.mark.parametrize("bad", ["capacity", "dtype", "alignment", "stride", "intermediate", "cycle"])
def test_product_alias_contract(monkeypatch, schedule, bad):
    problem = MatmulProblem(256, 128, 512)
    backend, plan = compiler.lower_schedule(problem, schedule, target=TARGET)
    a, b, c = [Array(key, list(shape)) for key, shape in zip("ABC", problem.buffer_shapes, strict=True)]
    c.shape[0] *= schedule.parts
    view = c if bad in ("capacity", "stride", "cycle") else a
    base = Array("base", [view.shape[0] * view.shape[1]])
    view.alias_of = Array("middle", list(view.shape), alias_of=base)
    if bad == "capacity":
        base.shape = [1]
    elif bad == "dtype":
        base.dtype = bfloat16
    elif bad == "alignment":
        base.align = 4
    elif bad == "stride":
        view.strides = [view.shape[1] + 1, 1]
    elif bad == "intermediate":
        view.alias_of.shape = [1]
    else:
        base.alias_of = view
    monkeypatch.setattr(KernelBuilder, "__init__", Mock(side_effect=AssertionError("built kernel")))
    with pytest.raises(PolyUnsupported):
        backend.emit(plan, "bad", arrays=[a, b, c], partial_count=schedule.parts)


def test_valid_reshaped_product_and_initial_output():
    backend, plan = compiler.lower_schedule(PRODUCT, SIMT, target=TARGET)
    arrays = [Array(key, [128, 128], alias_of=Array(key + "_storage", [16384])) for key in "ABC"]
    for accumulate in (True, False):
        kernel = backend.emit(plan, "product", arrays=arrays, accumulate=accumulate)
        assert kernel.requires_initial_output is accumulate


@pytest.mark.parametrize("bad", ["alias", "shape", "alignment", "offset"])
def test_epilogue_binding_before_product_and_reduction(monkeypatch, bad):
    from aic.core.codegen.nvgpu.epilogue.matmul import MatmulEpilogue
    from aic.core.linalg import Operand

    monkeypatch.setenv("AIC_VEC", "1")
    src, out = Array("src", [128, 128]), Array("out", [128, 128])
    bias = Array("bias", [128])
    operand = Operand(bias, dims=[1])
    stmt = SimpleNamespace(ins=[Operand(src, dims=[0, 1]), operand], out=Operand(out, dims=[0, 1]))
    epi = MatmulEpilogue(SimpleNamespace(consts=[]), src, stmt)
    assert epi.max_width == 4
    backend, plan = compiler.lower_schedule(PRODUCT, SIMT, target=TARGET)
    reduction = compiler.plan_split_reduction((128, 128), 2, (128, 128), epilogue=epi)
    if bad == "alias":
        bias.alias_of = Array("short", [127])
    elif bad == "shape":
        bias.shape = [127]
    elif bad == "alignment":
        bias.align = 4
    else:
        operand.off = [1]
    monkeypatch.setattr(KernelBuilder, "__init__", Mock(side_effect=AssertionError("built kernel")))
    with pytest.raises(PolyUnsupported):
        backend.emit(plan, "bad", arrays=[Array("A", [128, 128]), Array("B", [128, 128]), out, bias], epilogue=epi)
    with pytest.raises(PolyUnsupported):
        compiler.emit_program(PRODUCT, replace(SIMT, parts=2), epilogue=epi, target=TARGET)
    with pytest.raises(PolyUnsupported):
        compiler.reduce_partitions("bad", reduction, epilogue=epi)


@cuda
@pytest.mark.parametrize("schedule", [SIMT, MmaSyncSchedule((64, 64, 32, 2, 2))])
def test_kernel_initial_output_matches_execution(schedule):
    backend, plan = compiler.lower_schedule(PRODUCT, schedule, target=TARGET)
    arrays = [Array(k, list(shape)) for k, shape in zip("ABC", PRODUCT.buffer_shapes, strict=True)]
    a, b, c = [torch.ones(shape, device="cuda") for shape in PRODUCT.buffer_shapes]
    for accumulate in (False, True):
        kernel = backend.emit(plan, "check_c", arrays=arrays, accumulate=accumulate)
        assert kernel.requires_initial_output is accumulate
        mod = rt.load_kernels(kernel.text)
        launch = rt.Launcher(mod, "check_c", kernel.grid, kernel.block, kernel.smem, 3, kernel.scalars)
        c.fill_(7)
        launch([a, b, c])
        assert c.eq(PRODUCT.k + (7 if accumulate else 0)).all()
