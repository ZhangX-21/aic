"""Opt-in cache preparation and output projection dispatch."""
from types import SimpleNamespace

import pytest
import torch

from tests.modules.mla import shadow
from aic.module.mla import mla_ops


def test_selection(monkeypatch):
    monkeypatch.delenv("AIC_MLA_OPS", raising=False)
    assert mla_ops.selected_ops() == ()
    assert mla_ops.selected_ops(default=mla_ops.ALL_OPS) == mla_ops.ALL_OPS
    assert {"kvprep", "oproj"}.isdisjoint(mla_ops.ALL_OPS)
    for raw, expected in ((" , ", ()), (" kvprep,oproj, kvprep , ", ("kvprep", "oproj"))):
        monkeypatch.setenv("AIC_MLA_OPS", raw)
        assert mla_ops.selected_ops() == mla_ops.selected_ops(default=mla_ops.ALL_OPS) == expected


@pytest.fixture
def dispatch_stats(monkeypatch):
    monkeypatch.setattr(shadow, "STATS", {})
    with shadow.track_stats():
        yield


def test_projection_decline(monkeypatch, dispatch_stats):
    monkeypatch.delenv("AIC_MLA_STRICT", raising=False)
    assert mla_ops._gemm(mla_ops.ALL_OPS, "oproj", None, None) is None
    assert not shadow.STATS
    monkeypatch.setattr(mla_ops, "_kernel", lambda *args: lambda *args: None)
    assert mla_ops._gemm(("oproj",), "oproj", None, None) is None
    assert shadow.STATS["oproj"][:2] == [0, 1]
    monkeypatch.setenv("AIC_MLA_STRICT", "1")
    with pytest.raises(RuntimeError, match="oproj"):
        mla_ops._gemm(("oproj",), "oproj", None, None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_kv_preflight(monkeypatch):
    monkeypatch.setattr(mla_ops, "_K", {})
    use = ("kvprep", "knorm", "kvstore", "bmm_kc", "rope")
    qkv = torch.zeros(1, 1600, device="cuda", dtype=torch.bfloat16)
    layer = SimpleNamespace(q_lora_rank=1024, kv_lora_rank=512, qk_rope_head_dim=64,
                            qk_nope_head_dim=192, num_local_heads=16, qk_head_dim=256,
                            w_kc=qkv.new_empty(16, 192, 512),
                            kv_a_layernorm=SimpleNamespace(variance_epsilon=1e-6))
    kv = torch.full((8, 656), 42, device="cuda", dtype=torch.uint8)
    pos = torch.zeros(1, device="cuda", dtype=torch.long)
    args = layer, qkv, qkv.new_ones(512), qkv.new_ones((8, 64), dtype=torch.float32), pos, kv
    for missing in use:
        assert mla_ops._prepare_kv(set(use) - {missing}, *args, pos) is None
    for loc in (None, pos.float(), pos[:, None], pos.expand(2)):
        assert mla_ops._prepare_kv(use, *args, loc) is None
    layer.q_lora_rank = 512
    assert mla_ops._prepare_kv(use, *args, pos) is None
    assert (kv == 42).all()


@pytest.mark.parametrize("mode", ["cold", "missing", "hit", "error"])
def test_indexer_call_boundary(monkeypatch, mode):
    import sys
    from aic.module.mla.indexer_k import IndexerKStore
    from aic.module.mla.indexer_q import IndexerQ

    calls = []
    indexer = SimpleNamespace(fused_indexer_hadamard=True, is_neox_style=True)
    monkeypatch.setattr(mla_ops, "_kernel", lambda key, make: make())
    monkeypatch.delenv("AIC_MLA_STRICT", raising=False)
    if mode == "cold" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    device = "cuda" if mode == "cold" else "cpu"
    buf = torch.zeros(132 * 64, dtype=torch.uint8, device=device)

    def original(*args, **kwargs):
        calls.append("original")

    def bind(self, *args):
        if mode == "missing":
            return None

        def run(*inputs):
            calls.append("aic")
            if isinstance(self, IndexerKStore):
                buf[0] += 1
            if mode == "error":
                raise RuntimeError("after launch")

        return run

    di = SimpleNamespace(fused_k_indexer_norm_rope_store=original)
    monkeypatch.setitem(sys.modules, "sglang.srt.layers.attention.dsa", SimpleNamespace(dsa_indexer=di))
    monkeypatch.setitem(sys.modules, "sglang.srt.mem_cache", SimpleNamespace(memory_pool=SimpleNamespace()))
    if mode == "cold":
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    else:
        monkeypatch.setattr(IndexerKStore, "bind", bind)
        monkeypatch.setattr(IndexerQ, "bind", bind)
    q = torch.empty(1, 64, 128, dtype=torch.bfloat16, device=device)
    pos = torch.zeros(1, dtype=torch.long, device=device)
    table = torch.empty(1, 64, device=device)
    w = torch.empty(128, device=device)
    with mla_ops._patched(("kstore",), indexer, None):
        for fn, args in (
            (di.fused_k_indexer_norm_rope_store, (q[:, 0], buf, pos, w, w, 1e-5, table, pos, 64)),
            (mla_ops._prepare_indexer_q, (original, ("qidx",), indexer, q, q[..., 0].contiguous(), 1., table, pos)),
        ):
            calls.clear()
            if mode == "error":
                with pytest.raises(RuntimeError, match="after launch"):
                    fn(*args)
            else:
                fn(*args)
            assert calls == (["original"] if mode in ("cold", "missing") else ["aic"])
    assert buf.sum() == int(mode in ("hit", "error"))


def test_weight_refresh():
    w = torch.arange(12).reshape(3, 4).t()
    first = mla_ops._contig(w)
    w.add_(10)
    assert torch.equal(mla_ops._contig(w), w)
    assert not torch.equal(first, w)
    assert torch.equal(mla_ops._contig(w.detach()), w)


def test_nested_compressor(monkeypatch):
    import sys
    from concurrent.futures import ThreadPoolExecutor
    from aic.integration.sglang import c128_adapter as adapter

    def original():
        return "model"

    cv = SimpleNamespace(compress_forward=original, compress_norm_rope_store=original)
    monkeypatch.setitem(sys.modules, "sglang.srt.layers.attention.dsv4", SimpleNamespace(compressor_v2=cv))
    monkeypatch.setattr(adapter, "_c128_forward", lambda orig: "aic")
    monkeypatch.setenv("AIC_HCA_C128", "1")
    with ThreadPoolExecutor(1) as pool, adapter.c128_scope():
        assert cv.compress_forward() == "aic"
        assert pool.submit(lambda: cv.compress_forward()).result() == "model"
        with pytest.raises(RuntimeError), adapter.c128_scope():
            assert cv.compress_forward() == "aic"
            raise RuntimeError
        assert cv.compress_forward() == "aic"
    assert cv.compress_forward is cv.compress_norm_rope_store is original


def test_nested_adapters_isolate_forward_state(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "sglang.srt.layers.attention.dsa", SimpleNamespace(dsa_indexer=SimpleNamespace()))
    monkeypatch.setitem(sys.modules, "sglang.srt.mem_cache", SimpleNamespace(memory_pool=SimpleNamespace()))
    with mla_ops._patched((), None, None) as outer:
        outer.pmqa_event = 123
        with mla_ops._patched((), None, None) as inner:
            assert inner.pmqa_event is None
            inner.pmqa_event = 456
        assert outer.pmqa_event == 123


def test_push_capture_rejects_different_resources(monkeypatch):
    from weakref import ref
    from aic.module.mla.mla_workspace import push_key, push_workspace

    class Workspace:
        push_id = 42

    comm = SimpleNamespace(max_push_size=65536, config=SimpleNamespace(num_push_blocks=64))
    stream, group, ws = object(), object(), Workspace()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    key = push_key(stream, comm, group)
    cache = {key: ws, (key, 2, 1, 256): ref(ws)}
    for branch in ((0, 1, 256), (3, 1, 256), (2, 2, 256), (2, 1, 128)):
        with pytest.raises(RuntimeError, match="warm up"):
            push_workspace(cache, comm, group, *branch)
    cache[key] = Workspace()  # Reusing a device address does not inherit warmup.
    with pytest.raises(RuntimeError, match="warm up"):
        push_workspace(cache, comm, group, 2, 1, 256)
    cache[key] = ws
    assert push_workspace(cache, comm, group, 2, 1, 256) is ws
    with pytest.raises(RuntimeError, match="warm up"):
        push_workspace(cache, comm, object(), 2, 1, 256)
    comm.config.num_push_blocks = 32
    with pytest.raises(RuntimeError, match="warm up"):
        push_workspace(cache, comm, group, 2, 1, 256)
    comm.config.num_push_blocks = 64
    stream = object()
    with pytest.raises(RuntimeError, match="warm up"):
        push_workspace(cache, comm, group, 2, 1, 256)
    assert len(cache) == 2


def test_decode_cache_checks_kind_and_dtype(monkeypatch):
    from aic.module.mla import mla_decode

    monkeypatch.setattr(mla_decode, "resolve_chip", lambda *args: "sm_100a")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 0))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setenv("AIC_FUSE", "1")
    monkeypatch.delenv("AIC_MLIR_PRE", raising=False)
    x = torch.zeros(2, 3)
    cache = {("mla_knorm", x.device, "sm_100a", ((x.dtype, x.shape, x.stride()),), 128, None): object()}
    assert mla_decode.bind(cache, "mla_knorm", [x], 128) is next(iter(cache.values()))
    for kind, operand in (("mla_qnorm", x), ("mla_knorm", x.half())):
        with pytest.raises(mla_decode.ColdCapture):
            mla_decode.bind(cache, kind, [operand], 128)


@pytest.mark.parametrize("mode", ["offset", "decline", "missing", "hit", "error"])
def test_topk_original_mask(monkeypatch, mode):
    import sys

    calls = []
    logits = torch.zeros(1, 64)
    lengths = torch.tensor([12], dtype=torch.int32)
    starts = torch.tensor([2]) if mode == "offset" else None

    class Indexer:
        num_init_tokens, num_local_tokens = 1, 0

        def _mask_init_and_local_tokens(self, x, lens, row_starts=None):
            assert lens is lengths and row_starts is starts
            calls.append("mask")
            x[0, 0 if row_starts is None else 2] = torch.inf
            return x

    class Metadata:
        attn_metadata = SimpleNamespace(page_size=64, real_page_table=None)
        topk_transform_method = 1

        def get_seqlens_expanded(self):
            return lengths.clone()

        def topk_transform(self, x, k, **kwargs):
            assert kwargs["ks"] is starts
            assert x[0, 0 if starts is None else 2].isinf()
            calls.append("original")

    def launch(*args):
        calls.append("aic")
        if mode == "error":
            raise RuntimeError("launch failed")

    monkeypatch.setitem(sys.modules, "sglang.srt.layers.attention.dsa", SimpleNamespace(dsa_indexer=None))
    monkeypatch.setitem(sys.modules, "sglang.srt.mem_cache", SimpleNamespace(memory_pool=None))

    def bind(*args):
        from aic.core.errors import PolyUnsupported
        if mode == "missing":
            raise PolyUnsupported("no candidate")
        return None if mode == "decline" else args

    monkeypatch.setattr(mla_ops, "_kernel", lambda *args: SimpleNamespace(try_bind=bind, launch=launch))
    monkeypatch.delenv("AIC_MLA_STRICT", raising=False)
    indexer = Indexer()
    original = Metadata.topk_transform
    with mla_ops._patched(("topk",), indexer, Metadata):
        indexer._mask_init_and_local_tokens(logits, lengths, starts)
        if mode == "error":
            with pytest.raises(RuntimeError, match="launch failed"):
                Metadata().topk_transform(logits, 2048)
        else:
            Metadata().topk_transform(logits, 2048, ks=starts)
    assert calls == (["mask", "original"] if mode in ("offset", "decline", "missing") else ["aic"])
    assert Metadata.topk_transform is original and "_mask_init_and_local_tokens" not in vars(indexer)


def test_shadow_uses_reference_indices_and_returns_original(monkeypatch):
    calls = []
    counts = {"calls": 0}
    indices = object()
    monkeypatch.setattr(shadow, "_compare", lambda *args: calls.append("compare"))
    monkeypatch.setattr(shadow, "_compare_taps", lambda *args: calls.append("compare taps"))
    monkeypatch.setenv("AIC_MLA_SHADOW", "1")

    def run(layer, positions, x, fb, quant, use, fixed_topk=None, record=False):
        assert record and fixed_topk is (indices if use else None)
        calls.append(use)
        return x, {"topk": indices}

    def original(*args):
        calls.append("original")
        return 123

    hook = shadow.around_forward(("qnorm",), run, counts)
    assert hook(original, None, None, torch.zeros(1), None, None) == 123
    assert calls == [(), ("qnorm",), "compare taps", "original", "compare"]
    assert counts["calls"] == 1


def test_shadow_observations_preserve_original_inputs():
    taps = {}
    qkv = torch.arange(12).view(2, 6)
    shadow.record_qkv(taps, qkv)
    qkv.zero_()
    assert taps["qkv"][1, 5] == 11
    q_up = torch.arange(12).view(2, 6)
    shadow.record_q_up(taps, q_up, q_up[:, :3])
    assert taps["q_up"] is q_up and taps["q_up_nope"].is_contiguous()
    torch.testing.assert_close(taps["q_up_nope"], q_up[:, :3])
    indices = torch.tensor([[3, 1, 2]])
    shadow.record_topk(taps, indices)
    assert taps["topk"] is indices and indices.tolist() == [[3, 1, 2]]
    assert taps["topk_sorted"].tolist() == [[1, 2, 3]]


def test_complete_group_rejects_partial_or_mismatched_calls():
    from aic.backend import complete_group

    group = SimpleNamespace(kind="test", members=(1,), stmts=(1, 2))
    program = SimpleNamespace(groups=[group], stmts=[1, 2])
    assert complete_group(program, "test") is group
    with pytest.raises(ValueError):
        complete_group(program, "other")
    for groups in ([], [group, group]):
        with pytest.raises(ValueError):
            complete_group(SimpleNamespace(groups=groups, stmts=[1, 2]), "test")
    for members, stmts in (((), (1, 2)), ((1,), (1,)), ((1,), (2, 1))):
        program.groups = [SimpleNamespace(kind="test", members=members, stmts=stmts)]
        with pytest.raises(ValueError):
            complete_group(program, "test")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_wk_declines_before_launch(monkeypatch, dispatch_stats):
    from aic.module.mla.wk_proj import WkProj

    monkeypatch.setattr(mla_ops, "_K", {})
    monkeypatch.delenv("AIC_MLA_STRICT", raising=False)
    x = torch.ones(12289, device="cuda", dtype=torch.bfloat16)
    layer = SimpleNamespace(weight=x.new_ones(192, 4096))
    assert mla_ops._wk(("wk",), x[1:].view(3, 4096), layer) is None
    assert shadow.STATS["wk"][:2] == [0, 1]

    def fail(args):
        raise ValueError("after launch")

    monkeypatch.setattr(WkProj, "bind", lambda *a: fail)
    with pytest.raises(ValueError, match="after launch"):
        mla_ops._wk(("wk",), x[:-1].view(3, 4096), layer)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
                    reason="requires SM100")
def test_binding_refusal_does_not_poison_cache(monkeypatch):
    from aic.core.implementations import implementations
    from aic.module.mla.mla_core import MlaPartial, MlaCore
    from aic.module.mla.paged_topk import TopkPaged
    from aic.core.errors import PolyUnsupported

    def tensor(*shape, dtype=torch.int32):
        return torch.ones(shape, device="cuda", dtype=dtype)

    partial, core, topk = MlaPartial(), MlaCore(8), TopkPaged()
    lens = tensor(2)
    args = (tensor(2, 16, 512, dtype=torch.bfloat16), tensor(2, 16, 64, dtype=torch.bfloat16),
            tensor(64, 656, dtype=torch.uint8), tensor(2, 2048), lens, tensor(2, 128), lens, 0.1)
    scores = tensor(2, 4096, dtype=torch.float32), lens, tensor(2, 64)
    monkeypatch.setattr(implementations, "bind", lambda *args, **kw: None)
    for op, inputs in ((partial, args), (core, (*args, tensor(16, dtype=torch.float32))), (topk, scores)):
        with pytest.raises(PolyUnsupported):
            op(*inputs)
    assert not partial.cache and not core.cache and not core._plans and not topk._cache
    assert topk._stream is None
    calls = []
    topk.run(*scores, library=lambda *a: calls.append("library"))
    assert calls == ["library"]

    def fail(args):
        calls.append("launch")
        raise PolyUnsupported("after launch")

    monkeypatch.setattr(implementations, "bind", lambda *a, **kw: (fail, ()))
    with pytest.raises(PolyUnsupported, match="after launch"):
        topk.run(*scores, library=lambda *a: calls.append("library"))
    assert calls == ["library", "launch"]


def test_direct_kv_store_requires_same_unsharded_buffer(monkeypatch):
    import sys
    from aic.integration.sglang.mla import direct_kv_store

    class Pool:
        dsa_kv_cache_store_fp8 = True
        kv_scale_ue8m0 = write_loc_is_dcp_resolved = False
        requires_physical_write_loc = False
        _write_loc_dcp_span = 1
        start_layer = 4

    mp = SimpleNamespace(DSATokenToKVPool=Pool, MLATokenToKVPool=Pool)
    monkeypatch.setitem(sys.modules, "sglang.srt.mem_cache", SimpleNamespace(memory_pool=mp))
    pool = Pool()
    data = torch.zeros(8, 656, dtype=torch.uint8)
    pool.kv_buffer = [data]
    route = SimpleNamespace(view=pool, plain=True, view_layer_id=4)
    loc = torch.tensor([1, 2])
    assert direct_kv_store(route, 4, loc, data.view(8, 1, 656))
    assert not direct_kv_store(route, 4, loc, data.clone())
    assert not direct_kv_store(route, 4, object(), data)
    assert not direct_kv_store(route, 5, loc, data)
    for obj, attr, value in ((route, "plain", False), (pool, "_write_loc_dcp_span", 4),
                             (pool, "requires_physical_write_loc", True),
                             (pool, "write_loc_is_dcp_resolved", True), (pool, "kv_scale_ue8m0", True)):
        with monkeypatch.context() as patch:
            patch.setattr(obj, attr, value)
            assert not direct_kv_store(route, 4, loc, data)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_indexer_q_strided_positions(monkeypatch):
    from unittest.mock import Mock

    monkeypatch.setattr(mla_ops, "_K", {})
    monkeypatch.delenv("AIC_MLA_STRICT", raising=False)
    original = Mock()
    indexer = SimpleNamespace(fused_indexer_hadamard=True, is_neox_style=True)
    q = torch.empty(2, 64, 128, device="cuda", dtype=torch.bfloat16)
    args = (q, q.new_empty(2, 64), 1., torch.empty(32, 64, device="cuda"),
            torch.arange(4, device="cuda")[::2])
    assert mla_ops._prepare_indexer_q(original, ("qidx",), indexer, *args) is original.return_value
    original.assert_called_once_with(*args, hadamard=True, neox_style=True)


def test_scatter_decline_and_launch_error(monkeypatch):
    import sys
    from unittest.mock import Mock
    from aic.module.mla.mla_decode import ColdCapture
    from aic.module.mla.store_mla import SetMlaKvBuffer
    from aic.core.errors import PolyUnsupported

    original, dcp = Mock(), Mock()
    mp = SimpleNamespace(quantize_k_cache_separate=Mock(), set_mla_kv_buffer_triton=original,
                         set_mla_kv_buffer_dcp_sharded_triton=dcp)
    monkeypatch.setitem(sys.modules, "sglang.srt.layers.attention.dsa", SimpleNamespace(dsa_indexer=None))
    monkeypatch.setitem(sys.modules, "sglang.srt.mem_cache", SimpleNamespace(memory_pool=mp))
    op = SetMlaKvBuffer()
    launch = Mock(side_effect=PolyUnsupported("after launch"))
    monkeypatch.setattr(mla_ops, "_kernel", lambda key, make: op)
    dst = torch.empty(1, 656, dtype=torch.uint8)
    args = dst, torch.tensor([0]), dst.new_empty(1, 528), dst.new_empty(1, 128)
    op._bind = Mock(side_effect=[ColdCapture(), PolyUnsupported("missing"), (launch, args[2], args[3], dst, args[1])])
    with mla_ops._patched(("kvstore",), SimpleNamespace(), None):
        assert mp.set_mla_kv_buffer_dcp_sharded_triton is dcp
        for _ in range(2):
            mp.set_mla_kv_buffer_triton(*args)
            original.assert_called_once_with(*args)
            original.reset_mock()
        with pytest.raises(PolyUnsupported, match="after launch"):
            mp.set_mla_kv_buffer_triton(*args)
        original.assert_not_called()
    assert mp.set_mla_kv_buffer_triton is original


def test_shadow_perf_and_disabled(monkeypatch):
    counts = {"calls": 0}
    calls = []
    monkeypatch.setattr(shadow, "STATS", {})
    check = mla_ops._note

    def run(*args):
        calls.append(args[-1])
        mla_ops._note("qnorm", True)
        return "selected", None

    hook = shadow.around_forward(("qnorm",), run, counts)
    args = (lambda *a: "original", None, None, torch.zeros(1), None, None)
    monkeypatch.delenv("AIC_MLA_SHADOW", raising=False)
    assert hook(*args) == "original" and not calls and not counts["calls"]
    monkeypatch.setenv("AIC_MLA_SHADOW", "2")
    assert hook(*args) == "selected"
    assert calls == [("qnorm",)] and counts["calls"] == 1
    assert mla_ops._note is check
    mla_ops._note("qnorm", True)
    assert shadow.STATS["qnorm"][:2] == [1, 0]


def test_shadow_tracks_skips_and_bytes():
    n = len(shadow.TAPS)
    counts = {name: torch.zeros(2, n, dtype=torch.long) for name in ("skipped", "ntot", "ndiff")}
    counts["maxabs"] = torch.zeros(2, n)
    x = torch.tensor([1.])
    for other in ({}, {"out": x.int()}, {"out": x.view(1, 1)}):
        shadow._compare_taps(0, {"out": x}, other, counts)
    shadow._compare_taps(0, {"out": x[:0]}, {"out": x[:0]}, counts)
    shadow._compare_taps(0, {"out": x}, {"out": x + 1}, counts)
    i = shadow.TAPS.index("out")
    assert counts["skipped"][0, i] == 3
    assert counts["ntot"][0, i] == x.nbytes
    assert counts["ndiff"][0, i] == (x.view(torch.uint8) != (x + 1).view(torch.uint8)).sum()
    assert counts["maxabs"][0, i] == 1
