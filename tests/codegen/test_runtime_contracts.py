"""Host ABI, device binding and executable-program regression tests."""
import ctypes as ct
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from aic.targets.nvgpu import runtime as rt
from aic.core.codegen.nvgpu.matmul import compiler
from aic.targets.nvgpu.matmul import runtime
from aic.targets.nvgpu.common.collective import peer_ranges
from aic.targets.nvgpu.program import GpuProgram
from aic.importer import import_fx
from aic.core.errors import PolyUnsupported
from aic.problems.matmul import MatmulProblem
from aic.sched.nvgpu.common.schedule import SimtSchedule
from aic.sched.nvgpu.target import NvidiaTarget

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _ptr(value):
    return SimpleNamespace(data_ptr=lambda: value)


@pytest.mark.parametrize("pdl", [False, True])
@pytest.mark.parametrize("nested", [False, True])
def test_shared_argument_storage(monkeypatch, pdl, nested):
    # Read the actual driver ABI after another caller has completed its launch.
    local = threading.local()
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch._C, "_cuda_getDevice", lambda: 0, raising=False)
    monkeypatch.setattr(torch._C, "_cuda_getCurrentRawStream", lambda dev: local.stream, raising=False)
    entered, done = threading.Event(), threading.Event()
    seen = []

    def driver(*args):
        if nested:
            if local.stream == 101:
                second()
        elif local.stream == 101:
            entered.set()
            assert done.wait(10)
        stream = args[0]._obj.stream if pdl else args[-3].value
        seen.append((stream, *(ct.c_int64.from_address(addr).value for addr in args[-2])))
        return 0

    mod = Mock(device=torch.device("cuda:0"))
    mod.lib.cuLaunchKernel = mod.lib.cuLaunchKernelEx = driver
    call = rt.Launcher(mod, "probe", (1, 1, 1), (32, 1, 1), 0, 2, (7,), 1, pdl=pdl)
    blobs = (ct.c_int64(13), ct.c_int64(23))

    def first():
        local.stream = 101
        call([_ptr(11), _ptr(12)], blobs[:1])

    def second():
        if not nested:
            assert entered.wait(10)
        local.stream = 102
        call([_ptr(21), _ptr(22)], blobs[1:])
        done.set()

    if nested:
        first()
    else:
        with ThreadPoolExecutor(2) as pool:
            futures = [pool.submit(fn) for fn in (first, second)]
            for future in futures:
                future.result()
    assert seen == [(102, 21, 22, 7, 23), (101, 11, 12, 7, 13)]


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_wrong_device_rejected_before_lookup_or_launch():
    mod = Mock(device=torch.device("cuda:0"))
    with torch.cuda.device(1), pytest.raises(RuntimeError, match="module's device"):
        rt.Launcher(mod, "probe", (1, 1, 1), (32, 1, 1), 0, 1)
    mod.function.assert_not_called()
    with torch.cuda.device(0):
        call = rt.Launcher(mod, "probe", (1, 1, 1), (32, 1, 1), 0, 1)
    with torch.cuda.device(1), pytest.raises(RuntimeError, match="module's device"):
        call([_ptr(11)])
    mod.lib.cuLaunchKernel.assert_not_called()


def test_program_binding_requires_complete_emission(monkeypatch):
    target = NvidiaTarget("sm_100a")
    schedule = SimtSchedule((64, 64, 8, 4, 4), stages=1, parts=2)
    program = compiler.emit_program(MatmulProblem(128, 128, 128), schedule, target=target)
    monkeypatch.setattr(runtime, "compile_module", Mock(side_effect=AssertionError("compiled")))
    for bad in (replace(program, workspace=(1,)), replace(program, reduction=None),
                replace(program, input_shapes=((1, 128), (128, 128)))):
        with pytest.raises(PolyUnsupported, match="emit_program"):
            runtime.bind_program(bad, target)
    with pytest.raises(PolyUnsupported, match="initial output"):
        runtime.bind_program(replace(program, product=replace(program.product, requires_initial_output=True)), target)


def test_peer_ranges_require_exact_integers():
    peers = [1 << 20, 2 << 20, 3 << 20, 4 << 20]
    assert peer_ranges(1, 16384, 0, 8, peers)
    for bad in (8.0, 1.5, True, None):
        assert peer_ranges(1, 16384, 0, bad, peers) is None
    assert peer_ranges(1, 16384, 0, 8, [float(peers[0]), *peers[1:]]) is None


@cuda
def test_dense_alignment_reuse_and_graph():
    x = torch.ones(128, 128, device="cuda")
    args = import_fx(make_fx(lambda a: a + 1)(x), (x,), strided=False)
    for invalid in ([16], [0, 16], [16, 24], [True, 16]):
        with pytest.raises(ValueError, match="alignment"):
            GpuProgram(*args, arg_align=invalid)
    program = GpuProgram(*args, arg_align=[32, 32])
    offset = torch.ones(x.numel() + 4, device="cuda")[4:].view_as(x)
    assert offset.data_ptr() % 32 == 16
    program._plan()
    assert program._prep(x, 0).data_ptr() == x.data_ptr()
    assert program._prep(offset, 0).data_ptr() % 32 == 0
    with pytest.raises(ValueError, match="output"):
        program(x, out=[offset])
    torch.testing.assert_close(program(offset)[0], x + 1)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        program(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = program(x)[0]
        x.fill_(3)
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(out, x + 1)


@cuda
def test_concurrent_first_call_on_distinct_streams(monkeypatch):
    device = torch.cuda.current_device()
    inputs = [torch.full((128, 128), n, device="cuda", dtype=torch.float32) for n in (11, 21)]
    program = GpuProgram(*import_fx(make_fx(lambda a: a + 1)(inputs[0]), inputs[:1], strided=False))
    plan = Mock(wraps=program._plan)
    monkeypatch.setattr(program, "_plan", plan)
    barrier = threading.Barrier(2, timeout=15)
    streams = [torch.cuda.Stream() for _ in inputs]
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())

    def worker(i):
        with torch.cuda.device(device), torch.cuda.stream(streams[i]):
            barrier.wait()
            return [program(inputs[i])[0] for _ in range(16)]

    with ThreadPoolExecutor(2) as pool:
        outputs = list(pool.map(worker, range(2)))
    plan.assert_called_once()
    for stream, x, results in zip(streams, inputs, outputs):
        torch.cuda.current_stream().wait_stream(stream)
        for output in results:
            torch.testing.assert_close(output, x + 1)


def test_topk_cold_binds_cannot_share_scratch_across_streams(monkeypatch):
    from aic.module.mla import paged_topk

    op = paged_topk.TopkPaged()
    inputs = torch.empty(2, 4096), torch.empty(2, dtype=torch.int32), torch.empty(2, 64, dtype=torch.int32)
    local = threading.local()
    ready = threading.Barrier(2, timeout=10)
    build = Mock(return_value=(object(), (torch.zeros(16),)))
    monkeypatch.setattr(op, "_problem", lambda *args, binding: paged_topk.PagedTopkProblem(2, 4096, 4096, 64))
    monkeypatch.setattr(paged_topk, "build", build)
    monkeypatch.setattr(op, "_current_stream", lambda: local.stream)

    def cold_miss():
        ready.wait()
        return False

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", cold_miss)

    def bind(stream):
        local.stream = stream
        try:
            op.bind(*inputs)
        except ValueError as exc:
            assert "dedicated stream" in str(exc)
            return None
        return stream

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(bind, (1, 2)))
    build.assert_called_once()
    assert results.count(None) == 1 and op._stream in results


def test_gemm_binding_does_not_survive_reconstruction(monkeypatch):
    import pickle

    target = NvidiaTarget("sm_100a")
    schedule = SimtSchedule((64, 64, 8, 4, 4), stages=1, parts=2)
    program = compiler.emit_program(MatmulProblem(128, 128, 128), schedule, target=target)
    restored = pickle.loads(pickle.dumps(program))
    assert restored == program
    monkeypatch.setattr(runtime, "compile_module", Mock(side_effect=AssertionError("compiled")))
    for bad in (restored, replace(program), compiler.MatmulProgram(*program._binding_fields()),
                SimpleNamespace(**vars(program))):
        with pytest.raises(PolyUnsupported, match="emit_program"):
            runtime.bind_program(bad, target)
    # A stale association with a different workspace must fail even if present.
    stale = replace(program, workspace=(1,))
    object.__setattr__(stale, "_emission", program._emission)
    with pytest.raises(PolyUnsupported, match="emit_program"):
        runtime.bind_program(stale, target)


@cuda
def test_deferred_topk_rechecks_stream_before_launch(monkeypatch):
    from aic.module.mla import paged_topk

    op = paged_topk.TopkSplit()
    inputs = (torch.ones(2, 32768, device="cuda"), torch.full((2,), 32768, device="cuda", dtype=torch.int32),
              torch.zeros(2, 512, device="cuda", dtype=torch.int32))
    launcher = Mock()
    scratch = torch.zeros(16, device="cuda", dtype=torch.int32)
    monkeypatch.setattr(paged_topk, "build", lambda *args: (launcher, (scratch,)))
    bound = op.bind(*inputs)
    with torch.cuda.stream(torch.cuda.Stream()), pytest.raises(ValueError, match="binding stream"):
        op.launch(*bound)
    launcher.assert_not_called()
    op.launch(*bound)
    launcher.assert_called_once()
    assert launcher.call_args.args[0][-1] is scratch


@cuda
def test_attention_capture_rejects_cold_then_replays_warm(monkeypatch):
    from aic.targets.nvgpu.attention import runtime as attention
    from aic.targets.nvgpu.attention.program import AttnProgram
    from aic.core.dtypes import bfloat16
    from aic.problems.attention import AttentionProblem

    op = AttnProgram(AttentionProblem(1, 16, 1024, bfloat16, 0.125, 0, 1, "textbook"))
    q = torch.zeros(1, 16, 576, device="cuda", dtype=torch.bfloat16)
    kv = torch.ones(1, 1024, 576, device="cuda", dtype=torch.bfloat16)
    bind = Mock(wraps=attention._bind)
    monkeypatch.setattr(attention, "_bind", bind)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        cold = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cold, stream=stream):
            with pytest.raises(RuntimeError, match="warm up attention"):
                op(q, kv)
            q.zero_()
        assert not op.runtime.devices
        bind.assert_not_called()
        op(q, kv)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = op(q, kv)[0]
        kv.fill_(2)
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    assert bind.call_count == 2
    assert torch.equal(result, torch.full_like(result, 2))


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_topk_default_streams_on_distinct_devices_are_not_interchangeable(monkeypatch):
    from aic.module.mla import paged_topk

    op = paged_topk.TopkPaged()
    launcher = Mock()
    monkeypatch.setattr(paged_topk, "build", lambda *args: (launcher, ()))
    with torch.cuda.device(0), torch.cuda.stream(torch.cuda.default_stream(0)):
        inputs = (torch.ones(2, 4096, device="cuda"), torch.full((2,), 4096, device="cuda", dtype=torch.int32),
                  torch.zeros(2, 64, device="cuda", dtype=torch.int32))
        bound = op.bind(*inputs)
    with torch.cuda.device(1), torch.cuda.stream(torch.cuda.default_stream(1)):
        with pytest.raises(ValueError, match="binding stream"):
            op.launch(*bound)
    launcher.assert_not_called()


@pytest.mark.parametrize("change", ["shape", "address", "stride", "scratch", "overlap", "dtype", "negative"])
@cuda
def test_deferred_topk_rejects_stale_buffers(monkeypatch, change):
    from aic.module.mla import paged_topk

    op = paged_topk.TopkSplit()
    scores = torch.ones(2, 32768, device="cuda")
    lengths = torch.full((2,), 32768, device="cuda", dtype=torch.int32)
    pages = torch.zeros(2, 512, device="cuda", dtype=torch.int32)
    scratch = torch.zeros(1024, device="cuda", dtype=torch.int32)
    launcher = Mock()
    monkeypatch.setattr(paged_topk, "build", lambda *args: (launcher, (scratch,)))
    bound = op.bind(scores, lengths, pages)
    if change == "shape":
        scores.set_(scores.new_empty(1))
    elif change == "address":
        scores.set_(scores.clone())
    elif change == "stride":
        pages.as_strided_(pages.shape, (0, 1))
    elif change == "scratch":
        scratch.resize_(1)
    elif change == "overlap":
        pages.set_(scratch.view_as(pages))
    elif change == "dtype":
        scores.data = scores.view(torch.int32)
    else:
        torch._C._set_neg(scores, True)
    with pytest.raises(ValueError, match="buffers changed"):
        op.launch(*bound)
    if change == "scratch":
        with pytest.raises(ValueError, match="scratch changed"):
            op(scores, lengths, pages)
    launcher.assert_not_called()


@pytest.mark.parametrize("index", range(4))
@cuda
def test_topk_storage_capacity(monkeypatch, index):
    from aic.module.mla import paged_topk

    op = paged_topk.TopkSplit()
    scores = torch.ones(2, 32772, device="cuda")[:, 4:]
    lengths = torch.full((3,), 32768, device="cuda", dtype=torch.int32)[1:]
    pages = torch.zeros(2, 513, device="cuda", dtype=torch.int32)[:, 1:]
    scratch = torch.zeros(1024, device="cuda", dtype=torch.int32)
    inputs = scores, lengths, pages
    launcher = Mock()
    monkeypatch.setattr(paged_topk, "build", lambda *args: (launcher, (scratch,)))
    assert op.try_bind(scores, lengths.long(), pages) is None
    assert not op._cache
    bound = op.bind(*inputs)
    storage = (*inputs, scratch)[index].untyped_storage()
    storage.resize_(storage.nbytes() - 4)
    with pytest.raises(ValueError, match="buffers changed"):
        op.launch(*bound)
    if index != 3:
        assert not op.supports(*inputs)
        with pytest.raises(ValueError, match="exceeds its storage"):
            op.try_bind(*inputs)
        with pytest.raises(ValueError, match="exceeds its storage"):
            paged_topk.TopkSplit()(*inputs)
    with pytest.raises(ValueError):
        op(*inputs)
    launcher.assert_not_called()


@cuda
def test_deferred_topk_allows_value_updates_and_rebind(monkeypatch):
    from aic.module.mla import paged_topk

    op = paged_topk.TopkPaged()
    inputs = (torch.ones(2, 4096, device="cuda"), torch.full((2,), 4096, device="cuda", dtype=torch.int32),
              torch.zeros(2, 64, device="cuda", dtype=torch.int32))
    launcher = Mock()
    build = Mock(return_value=(launcher, ()))
    monkeypatch.setattr(paged_topk, "build", build)
    bound = op.bind(*inputs)
    inputs[0].zero_()
    op.launch(*bound)
    inputs[0].set_(inputs[0].clone())
    op.launch(*op.bind(*inputs))
    build.assert_called_once()
    assert launcher.call_count == 2


def test_topk_residency_propagates_driver_error():
    from aic.targets.nvgpu.sm100.paged_topk import resident

    launcher = Mock()
    query = launcher.lib.cuOccupancyMaxActiveClusters
    query.return_value = 700
    with pytest.raises(RuntimeError, match="cuOccupancyMaxActiveClusters failed: 700"):
        resident(launcher, 4, 2, (256, 1, 1), 0)
    query.return_value = 0
    assert not resident(launcher, 4, 2, (256, 1, 1), 0)

    def sufficient(count, fn, cfg):
        ct.cast(count, ct.POINTER(ct.c_int))[0] = 2
        return 0

    query.side_effect = sufficient
    assert resident(launcher, 4, 2, (256, 1, 1), 0)


@pytest.mark.parametrize("second", [2, 3])
def test_metadata_concurrent_misses_share_module(monkeypatch, second):
    from aic.module.mla.mla_meta import SeqlensExpand
    from aic.targets.nvgpu.sm100.mla import metadata_binding as backend

    op = SeqlensExpand()
    misses = threading.Barrier(2, timeout=10)
    launches = threading.Barrier(2, timeout=10)

    def cold():
        misses.wait()
        return False

    # Both calls must be able to submit concurrently after binding.
    launch = Mock(side_effect=lambda tensors: launches.wait())
    load = Mock(return_value=object())
    create = Mock(return_value=launch)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 0))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", cold)
    monkeypatch.setattr(backend, "load_kernels", load)
    monkeypatch.setattr(backend, "Launcher", create)

    def worker(n):
        lengths = torch.ones(n, dtype=torch.int32)
        submit = op._launcher(lengths.device, "expand", (n, n), (n,))
        submit((lengths, lengths, lengths))

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(worker, (2, second)))
    load.assert_called_once()
    assert create.call_count == len(op.launchers) == len({2, second})
    assert launch.call_count == 2


@pytest.fixture
def scatter_inputs():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("requires SM100")
    x = torch.ones(2, 528, device="cuda", dtype=torch.uint8)
    return x, x.new_zeros(2, 128), x.new_zeros(4, 656), torch.arange(1, 3, device="cuda", dtype=torch.int32)


@pytest.mark.parametrize("adapter", [False, True])
def test_store_rechecks_inputs_on_each_call(monkeypatch, scatter_inputs, adapter):
    from aic.module.mla import store_mla

    op = store_mla.SetMlaKvBuffer()
    call = op.try_scatter if adapter else op
    launch = Mock()
    monkeypatch.setattr(store_mla.implementations, "bind", lambda *a, **kw: launch)
    x, rope, dst, loc = scatter_inputs
    call(dst, loc, x, rope)
    x.fill_(2)
    call(dst, loc, x, rope)
    assert launch.call_count == 2
    launch.reset_mock()
    for bad_loc in (loc.view(torch.float32), loc._neg_view(), loc[:1]):
        with pytest.raises(ValueError):
            call(dst, bad_loc, x, rope)
    dst.set_(dst.new_empty(1))
    with pytest.raises(ValueError):
        call(dst, loc, x, rope)
    launch.assert_not_called()


def test_store_reuses_only_fully_validated_views(scatter_inputs, monkeypatch):
    from aic.module.mla import store_mla

    op = store_mla.SetMlaKvBuffer()
    launch = Mock()
    monkeypatch.setattr(store_mla.implementations, "bind", lambda *a, **kw: launch)
    x, rope, dst, loc = scatter_inputs
    other = dst.clone()
    for target in (dst, other):
        op(target, loc, x, rope)
    # Alternating addresses should reuse both validated layouts even as values change.
    hits = op._validated_layout.cache_info().hits
    x.fill_(3)
    for target in (dst, other):
        op(target, loc, x, rope)
    assert op._validated_layout.cache_info().hits == hits + 2
    assert launch.call_count == 4
    launch.reset_mock()

    with pytest.raises(ValueError, match="latent rows"):
        store_mla.StoreMla()(x, rope, dst, loc)
    with pytest.raises(ValueError, match="overlaps"):
        op(dst, loc, dst.flatten()[:x.numel()].view_as(x), rope)
    with pytest.raises(ValueError, match="aligned"):
        op(dst.new_empty(1 + dst.numel())[1:].view_as(dst), loc, x, rope)
    for index, operand in ((0, x.new_empty(2, 529)[:, :528]),
                           (1, rope.new_empty(2, 129)[:, :128]),
                           (3, loc.new_empty(4)[::2])):
        args = list(scatter_inputs)
        args[index] = operand
        with pytest.raises(ValueError):
            op(args[2], args[3], args[0], args[1])
    launch.assert_not_called()


def test_store_cache_hit_reuses_problem_and_checks_capacity(monkeypatch, scatter_inputs):
    from aic.module.mla import store_mla

    monkeypatch.delenv("AIC_COMPUTE_REGIONS", raising=False)
    problem = Mock(wraps=store_mla.cache_problem)
    monkeypatch.setattr(store_mla, "cache_problem", problem)
    launch = Mock()
    monkeypatch.setattr(store_mla.implementations, "bind", lambda *a, **kw: launch)
    op = store_mla.SetMlaKvBuffer()
    x, rope, dst, loc = scatter_inputs
    op(dst, loc, x, rope)
    target = dst.clone()
    op(target, loc, x, rope)
    problem.assert_called_once()
    op(dst, loc.long(), x, rope)
    op(dst.new_empty(4, 672)[:, :656], loc, x, rope)
    monkeypatch.setenv("AIC_COMPUTE_REGIONS", "1")
    op(dst, loc, x, rope)
    assert problem.call_count == 4

    # Shrink the storage without updating the logical view. Never launch on it.
    launch.reset_mock()
    target.untyped_storage().resize_(target.nbytes - 1)
    with pytest.raises(ValueError, match="exceeds its storage"):
        op(target, loc, x, rope)
    launch.assert_not_called()


def test_store_concurrent_misses(monkeypatch, scatter_inputs):
    from aic.targets.nvgpu.sm100.mla import store_binding
    from aic.module.mla.store_mla import SetMlaKvBuffer

    op = SetMlaKvBuffer()
    ready = threading.Barrier(2, timeout=10)
    load, launcher = Mock(), Mock()
    monkeypatch.setattr(store_binding, "load_kernels", load)
    monkeypatch.setattr(store_binding, "Launcher", launcher)

    def cold_miss():
        ready.wait()
        return False

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", cold_miss)

    def invoke(_):
        with torch.cuda.device(scatter_inputs[0].device):
            x, rope, dst, loc = scatter_inputs
            op(dst, loc, x, rope)

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(invoke, range(2)))
    load.assert_called_once()
    launcher.assert_called_once()
    assert launcher.return_value.call_count == 2


def test_store_immediate_dispatch(scatter_inputs, monkeypatch):
    from aic.module.mla.store_mla import KQuantSeparate, SetMlaKvBuffer

    x, rope, dst, loc = scatter_inputs
    scatter, quant = SetMlaKvBuffer(), KQuantSeparate()
    latent = x[:, :512].bfloat16().contiguous()
    rotary = rope[:, :64].bfloat16()
    with monkeypatch.context() as ctx:
        ctx.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        assert not scatter.try_scatter(dst, loc, x, rope)
        assert quant.try_quant(latent, rotary) is None
    codes, parts = quant.try_quant(latent, rotary)
    assert codes.shape == x.shape and parts.shape == rope.shape
    assert scatter.try_scatter(dst, loc, x, rope)
    assert torch.equal(dst[1:3], torch.cat((x, rope), dim=1))
    monkeypatch.setattr(scatter, "_run", Mock(side_effect=PolyUnsupported("after launch")))
    with pytest.raises(PolyUnsupported, match="after launch"):
        scatter.try_scatter(dst, loc, x, rope)


@cuda
def test_hca_output_fallback_only_on_cold_capture(monkeypatch):
    from aic.module.hca import hca_tail
    from aic.module.runtime import ColdCapture

    if torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("requires SM100")
    x = torch.zeros(2, 4096, device="cuda", dtype=torch.bfloat16)
    args = x, torch.arange(2, device="cuda"), None, None, 1, 4096
    original = Mock()
    monkeypatch.setattr(torch.ops.sglang, "module_attention", SimpleNamespace(default=original), raising=False)
    monkeypatch.setenv("AIC_HCA_TAIL", "1")
    monkeypatch.delenv("AIC_MLA_TAIL", raising=False)
    output = object.__new__(hca_tail.HcaOutput)
    output.prepare = Mock(side_effect=[ColdCapture(), RuntimeError("driver failure")])
    monkeypatch.setattr(hca_tail, "_resolver", lambda *_: SimpleNamespace(output=output))
    monkeypatch.setattr(hca_tail, "_ready", lambda *_: True)
    assert hca_tail.aic_module_attention(*args) is original.return_value
    with pytest.raises(RuntimeError, match="driver failure"):
        hca_tail.aic_module_attention(*args)
    original.assert_called_once_with(*args, True)


@pytest.mark.parametrize("failure", [None, "launcher", "resident", "scratch", "single"])
def test_topk_releases_only_unpublished_modules(monkeypatch, failure):
    from aic.targets.nvgpu.sm100 import paged_topk as backend
    from aic.problems.mla.topk import PagedTopkProblem

    width = 4096 if failure == "single" else 33088
    problem = PagedTopkProblem(2, width, width, width // 64)
    modules = []

    def load(text):
        if modules:
            modules[-1].unload.assert_called_once_with()
        modules.append(Mock())
        return modules[-1]

    monkeypatch.setattr(backend, "verify_paged_topk", Mock())
    monkeypatch.setattr(backend, "load_kernels", load)
    monkeypatch.setattr(backend, "gen_select_kernel", lambda cfg: ("cluster", "text"))
    monkeypatch.setattr(backend, "gen_topk_kernel", lambda cfg: ("single", "text", 0))
    launcher = Mock()
    query = Mock(return_value=failure == "scratch")
    zeros = Mock()
    monkeypatch.setattr(backend, "Launcher", launcher)
    monkeypatch.setattr(backend, "resident", query)
    monkeypatch.setattr(backend, "torch", SimpleNamespace(zeros=zeros, int32=torch.int32))
    kwargs = dict(program=None, problem=problem, device="cuda", ni=0, nl=0, budget=None)
    if failure:
        target = {"launcher": launcher, "single": launcher, "resident": query, "scratch": zeros}[failure]
        target.side_effect = RuntimeError(failure)
        with pytest.raises(RuntimeError, match=failure):
            backend.bind_paged_topk(**kwargs)
        assert len(modules) == 1
        modules[0].unload.assert_called_once_with()
    else:
        chosen, scratch = backend.bind_paged_topk(**kwargs)
        assert len(modules) > 1 and chosen is launcher.return_value
        assert scratch == (zeros.return_value,)
        for mod in modules[:-1]:
            mod.unload.assert_called_once_with()
        modules[-1].unload.assert_not_called()


@pytest.mark.parametrize("stage", ["partial", "combine"])
@cuda
def test_mla_immediate_dispatch(monkeypatch, stage):
    from aic.core.implementations import implementations
    from aic.core.codegen.nvgpu.sm100.mla.core_lowering import lower_partial
    from aic.module.mla.mla_core import MlaPartial, CombineLocal

    if torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("needs SM100")

    def tensor(*shape, dtype=torch.int32):
        return torch.ones(shape, device="cuda", dtype=dtype)

    if stage == "partial":
        op = MlaPartial()
        attempt = op.try_partial
        args = (tensor(2, 16, 512, dtype=torch.bfloat16), tensor(2, 16, 64, dtype=torch.bfloat16),
                tensor(64, 656, dtype=torch.uint8), tensor(2, 2048), tensor(2), tensor(2, 128), tensor(2), 0.1)
    else:
        op = CombineLocal()
        attempt = op.try_combine
        args = (*(tensor(*shape, dtype=torch.float32) for shape in
                  ((2, 34, 16, 512), (2, 34, 16), (2, 34, 16), (16,))), 34)

    assert not hasattr(op, "bind") and not hasattr(op, "run")
    launcher = Mock()
    bind = Mock(return_value=None)
    monkeypatch.setattr(implementations, "bind", bind)
    assert attempt(*args) is None and not op.cache
    bind.side_effect = RuntimeError("driver failure")
    with pytest.raises(RuntimeError, match="driver failure"):
        attempt(*args)
    bind.side_effect = lambda kind, **kw: (lower_partial(kw["problem"]), launcher) if stage == "partial" else launcher
    assert attempt(*args) is not None
    launcher.assert_called_once()
    launcher.reset_mock()
    with torch.cuda.stream(torch.cuda.Stream()):
        assert attempt(*args) is None
        with pytest.raises(ValueError, match="stream"):
            op(*args)
    assert attempt(args[0].new_empty(1), *args[1:]) is None
    launcher.assert_not_called()
    launcher.side_effect = ValueError("after launch")
    with pytest.raises(ValueError, match="after launch"):
        attempt(*args)
    launcher.assert_called_once()
    assert bind.call_count == 3


@pytest.mark.parametrize("entry,second", [("module", 1), ("backend", 1), ("backend", 2)])
def test_mhc_concurrent_cold_binding(monkeypatch, entry, second):
    from aic.targets.nvgpu.sm100 import mhc as backend
    from aic.module.mhc import mhc
    from aic.importer.mhc import allreduce
    from aic.problems.mhc.ar import MhcProblem

    scalars = (1e-6, 2e-6, 3e-6, 1.75, 2, 4e-6)
    misses = threading.Barrier(2, timeout=10)
    local = threading.local()

    def cold():
        if not getattr(local, "entered", False):
            local.entered = True
            misses.wait()
        return False

    source = Mock(wraps=allreduce.import_mhc_ar)
    load = Mock(return_value=object())
    create = Mock(side_effect=lambda *args, **kwargs: object())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", cold)
    monkeypatch.setattr(mhc, "_BOUND", {})
    monkeypatch.setattr(allreduce, "import_mhc_ar", source)
    monkeypatch.setattr(backend, "_MODULES", {})
    monkeypatch.setattr(backend, "_LAUNCHERS", {})
    monkeypatch.setattr(backend, "match_mhc_ar", Mock())
    monkeypatch.setattr(backend, "kernels_ptx", Mock(return_value="ptx"))
    monkeypatch.setattr(backend, "PtxModule", load)
    monkeypatch.setattr(backend, "Launcher", create)

    def bind(n):
        if entry == "module":
            return mhc._launcher(n, False, False, scalars, None)
        return backend.bind_mhc(problem=MhcProblem(n, 0, False, False), scalars=scalars,
                                binding=None, program=object())

    with ThreadPoolExecutor(2) as pool:
        first, other = pool.map(bind, (1, second))
    if entry == "module":
        source.assert_called_once()
    assert first is not None and (first is other) == (second == 1)
    load.assert_called_once()
    assert create.call_count == len({1, second})
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert bind(1) is first
    assert bind(3) is None


@cuda
def test_metadata_lru_keeps_recent_warmups_for_capture():
    from aic.module.mla.mla_meta import SeqlensExpand

    if torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("requires SM100")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        op = SeqlensExpand()
        lengths = torch.ones(1, dtype=torch.int32, device="cuda")
        for capacity in range(1, 129):
            op(lengths, lengths, capacity)
        # Refresh the oldest entry, then force eviction of the second oldest.
        op(lengths, lengths, 1)
        op(lengths, lengths, 129)
        assert len(op.launchers) == 128
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            with pytest.raises(RuntimeError, match="warm metadata"):
                op(lengths, lengths, 2)
            outputs = [op(lengths, lengths, size) for size in (1, 128, 129)]
        graph.replay()
        assert all(out[0].item() == 1 for out in outputs)

        # Once captured, replay must outlive all three launcher cache entries.
        for capacity in range(130, 258):
            op(lengths, lengths, capacity)
        assert len(op.launchers) == 128 and len(op.modules) == 1
        for out in outputs:
            out.fill_(-1)
        graph.replay()
        assert all(out[0].item() == 1 for out in outputs)


@cuda
def test_metadata_warm_capture_is_independent_of_shared_mlir_cache(monkeypatch):
    from functools import lru_cache
    from aic.targets.nvgpu.common import cache
    from aic.module.mla import mla_meta

    if torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("requires SM100")
    # Isolate the shared cache and force eviction with only two other calls.
    shared = lru_cache(maxsize=2)(cache._compile_cache.__wrapped__)
    monkeypatch.setattr(cache, "_compile_cache", shared)
    monkeypatch.setenv("AIC_COMPUTE_REGIONS", "0")
    problem = Mock(wraps=mla_meta.cache_problem)
    window = Mock(wraps=mla_meta.MetaProblem)
    monkeypatch.setattr(mla_meta, "cache_problem", problem)
    monkeypatch.setattr(mla_meta, "MetaProblem", window)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        lengths = torch.ones(1, dtype=torch.int32, device="cuda")
        table = lengths.new_zeros(1, 1)
        expand, other = mla_meta.SeqlensExpand(), mla_meta.SeqlensExpand()
        rows = mla_meta.WindowRows(128, 64)
        expand(lengths, lengths, 1)
        rows(1, lengths, table)
        for size in (2, 3):
            other(lengths, lengths, size)
        assert shared.cache_info().misses == 4
        problem.reset_mock()
        window.reset_mock()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            with pytest.raises(RuntimeError, match="warm metadata"):
                expand(lengths, lengths, 2)
            with pytest.raises(RuntimeError, match="warm metadata"):
                rows(2, lengths, table)
            x = expand(lengths, lengths, 1)
            _, y, _ = rows(1, lengths, table)
        graph.replay()
        assert x.item() == y.item() == 1
        assert expand(lengths, lengths, 0).numel() == 0
        assert expand(lengths[:0], lengths[:0], 3).numel() == 3
        problem.assert_not_called()
        window.assert_not_called()
        assert shared.cache_info().misses == 4
        monkeypatch.setenv("AIC_COMPUTE_REGIONS", "1")
        expand(lengths, lengths, 1)
        expand(lengths, lengths, 1)
        problem.assert_called_once_with("expand", (1, 1), regions=True)


@cuda
def test_kvprep_warm_capture_is_independent_of_shared_mlir_cache(monkeypatch):
    from functools import lru_cache
    from aic.targets.nvgpu.common import cache
    from aic.module.mla import kvprep
    from aic.module.mla.mla_meta import SeqlensExpand

    if torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("requires SM100")
    shared = lru_cache(maxsize=2)(cache._compile_cache.__wrapped__)
    monkeypatch.setattr(cache, "_compile_cache", shared)
    monkeypatch.setenv("AIC_COMPUTE_REGIONS", "0")
    problem = Mock(wraps=kvprep.KvPrepProblem)
    match = Mock(wraps=kvprep.cache_problem)
    monkeypatch.setattr(kvprep, "KvPrepProblem", problem)
    monkeypatch.setattr(kvprep, "cache_problem", match)

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        op = kvprep.MlaKvPrep(1e-6)
        qkv = torch.ones(2, 1600, device="cuda", dtype=torch.bfloat16)
        args = (qkv, qkv.new_ones(512), qkv.new_ones(4, 64, dtype=torch.float32),
                torch.arange(2, device="cuda"))
        loc = torch.arange(1, 3, device="cuda", dtype=torch.int32)
        dst = qkv.new_zeros(4, 656, dtype=torch.uint8)
        latent, rotary = dst.new_empty(2, 528), dst.new_empty(2, 128)
        op(*args, kv_buffer=dst, loc=loc)
        op(*args, nope_part=latent, rope_part=rotary)
        expected = dst.clone()
        assert problem.call_count == match.call_count == 2

        other = SeqlensExpand()
        lengths = loc.new_ones(1)
        for size in (2, 3):
            other(lengths, lengths, size)
        assert shared.cache_info().misses == 4
        problem.reset_mock()
        match.reset_mock()
        # A change in slot width is a cold launch even for the same tensors.
        wide = loc.long()
        replacement = torch.zeros_like(dst)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            with pytest.raises(ValueError, match="warm up"):
                op.prepare(*args, kv_buffer=dst, loc=wide)
            op(*args, kv_buffer=replacement, loc=loc)
            op(*args, nope_part=latent, rope_part=rotary)
        latent.zero_()
        rotary.zero_()
        graph.replay()
        assert torch.equal(replacement, expected)
        assert torch.equal(latent, expected[1:3, :528])
        assert torch.equal(rotary, expected[1:3, 528:])
        with pytest.raises(ValueError, match="overlapping"):
            op.prepare(*args, nope_part=latent, rope_part=latent.flatten()[:256].view(2, 128))
        problem.assert_not_called()
        match.assert_not_called()
        assert shared.cache_info().misses == 4

        monkeypatch.setenv("AIC_COMPUTE_REGIONS", "1")
        op(*args, kv_buffer=dst, loc=loc)
        op(*args, kv_buffer=dst, loc=loc)
        problem.assert_called_once()
        match.assert_called_once()
        assert match.call_args.kwargs == {"regions": True}


@cuda
def test_kvprep_first_bind_and_failure_boundary(monkeypatch):
    from aic.module.mla import kvprep

    if torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("requires SM100")
    op = kvprep.MlaKvPrep(1e-6)
    qkv = torch.ones(2, 1600, device="cuda", dtype=torch.bfloat16)
    args = (qkv, qkv.new_ones(512), qkv.new_ones(4, 64, dtype=torch.float32), torch.arange(2, device="cuda"))
    dst = qkv.new_zeros(4, 656, dtype=torch.uint8)
    loc = torch.arange(1, 3, device="cuda", dtype=torch.int32)
    bind = Mock(side_effect=RuntimeError("driver failure"))
    monkeypatch.setattr(kvprep.implementations, "bind", bind)
    with pytest.raises(RuntimeError, match="driver failure"):
        op(*args, kv_buffer=dst, loc=loc)
    assert not op.cache

    launch = Mock()
    bind.reset_mock()
    bind.side_effect = None
    bind.return_value = launch
    match = Mock(wraps=kvprep.cache_problem)
    monkeypatch.setattr(kvprep, "cache_problem", match)
    misses = threading.Barrier(2, timeout=10)
    stream = torch.cuda.current_stream()

    def cold():
        misses.wait()
        return False

    def prepare():
        with torch.cuda.device(qkv.device), torch.cuda.stream(stream):
            return op.prepare(*args, kv_buffer=dst, loc=loc)[0]

    with monkeypatch.context() as ctx:
        ctx.setattr(torch.cuda, "is_current_stream_capturing", cold)
        with ThreadPoolExecutor(2) as pool:
            results = [pool.submit(prepare) for _ in range(2)]
            assert all(f.result() is launch for f in results)
    match.assert_called_once()
    bind.assert_called_once()
    launch.assert_not_called()
    launch.side_effect = ValueError("after launch")
    with pytest.raises(ValueError, match="after launch"):
        op(*args, kv_buffer=dst, loc=loc)
    launch.assert_called_once()


@cuda
def test_poly_rebuilds_and_reuses_unaligned_variant(monkeypatch):
    from aic.targets.nvgpu import poly
    from aic.targets.nvgpu.linalg import read_linalg
    from aic.targets.nvgpu.program import bind_poly

    data = torch.randn(32, 260, device="cuda")
    aligned, offset = data[:, :256], data[:, 1:257]
    fn = lambda x: (x.relu(),)
    text, shapes = import_fx(make_fx(fn)(aligned), (aligned,), strided=True)
    source = read_linalg(text)
    builds = Mock(wraps=poly.build_gpu_module)
    fallback = Mock(side_effect=fn)
    monkeypatch.setattr(poly, "build_gpu_module", builds)
    run = bind_poly(source, fallback, text, shapes, [data.dtype], block=(32, 8), dump_dir=None)
    for x in (aligned, offset, offset, aligned):
        actual, = run(x)
        torch.testing.assert_close(actual, x.relu())
    fallback.assert_not_called()
    assert builds.call_count == 2
    initial, variant = builds.call_args_list
    assert initial.args[0] is source and variant.args[0] is not source
    assert initial.kwargs["chip"] == variant.kwargs["chip"]
    assert [call.args[0].arrays[0].align for call in (initial, variant)] == [16, 4]
    negative = torch._neg_view(offset)
    actual, = run(negative)
    torch.testing.assert_close(actual, negative.relu())
    fallback.assert_called_once_with(negative)
    assert builds.call_count == 2


@cuda
def test_renamed_arguments_bind_views_temporaries_and_copies():
    from aic.targets.nvgpu.linalg import read_linalg

    def compute(x):
        return x.view(2, 16), x.relu().view(4, 2, 4), x.view(8, 4).relu()

    x = torch.arange(-16, 16, dtype=torch.float32, device="cuda").view(4, 8)
    text, shapes = import_fx(make_fx(compute)(x), (x,), strided=True)
    prog = read_linalg(text)
    names = ("%source", "%view", "%reshaped", "%result")
    rename = dict(zip(prog.argument_indices(), names, strict=True))
    prog.func_args = [(rename[name], ty) for name, ty in prog.func_args]
    for arr in prog.arrays:
        if arr.is_arg:
            arr.ssa = rename[arr.ssa]
    prog.copies = [(src, rename[dst]) for src, dst in prog.copies]

    program = GpuProgram(prog, shapes, arg_align=[4, 16, 16, 8])
    assert program.specialized is None
    expected = compute(x)
    provided = [torch.empty_like(t) for t in expected]
    result = program(x, out=provided)
    for actual, out, ref in zip(result, provided, expected, strict=True):
        assert actual is out and torch.equal(actual, ref)
    assert len(program.tmp_specs) == 1
    assert program.copy_plan == [(0, 1, (2, 16)), (4, 2, (4, 2, 4))]
    assert all(a.align == 4 for a in prog.arrays if a.storage_root().ssa == "%source")


def test_renamed_strided_input_guards_use_the_signature():
    from aic.targets.nvgpu import poly
    from aic.targets.nvgpu.linalg import read_linalg

    x = torch.ones(4, 16)[:, :8]
    text, _ = import_fx(make_fx(torch.relu)(x), (x,), strided=True)
    prog = read_linalg(text)
    prog.func_args[0] = ("%pitched", prog.func_args[0][1])
    prog.arrays[0].ssa = "%pitched"
    spec = SimpleNamespace(input_alignment={"%pitched": 8})
    assert poly.input_contracts(prog, [spec], (0,)) == ({0: 8}, ())
