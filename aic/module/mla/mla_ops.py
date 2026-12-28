"""Shared low-latency MLA forward for MlaTail, selected operators."""
import os

import torch

from aic.core.errors import PolyUnsupported
from .mla_decode import try_bind
from .mla_workspace import push_workspace
from aic.module.communication.agpush import valid_payload
from aic.sched.nvgpu.sm100.mla.bmm import supports_bmm_rows
from aic.sched.nvgpu.sm100.mla.wk_proj import supports_wk_rows
from aic.sched.nvgpu.target import supports_sm100_decode
from aic.integration.sglang import mla as adapters

ALL_OPS = ("qnorm", "knorm", "wk", "kstore", "qidx", "rope", "kvstore", "bmm_kc", "pmqa", "topk", "partial", "combine", "bmm_vc", "agpush", "bcast", "meta", "postmix", "gatequant", "vcag", "qkv_a", "wq_b", "q_b", "gate")
_K = {}                  # lazily built aic kernels


def selected_ops(*, default=()):
    """Use identical explicit selections and stable warmup keys in both paths."""
    raw = os.environ.get("AIC_MLA_OPS")
    if raw is None:
        return default
    return tuple(dict.fromkeys(name.strip() for name in raw.split(",") if name.strip()))


def _query_suffix(prefix, suffix, kvb):
    """KC rotates the suffix in the prefix's backing storage."""
    if (prefix.ndim != 3 or suffix.shape != (*prefix.shape[:2], 64)
            or suffix.device != prefix.device or suffix.dtype != prefix.dtype
            or suffix.is_neg() or suffix.stride() != prefix.stride()
            or suffix.data_ptr() != prefix.data_ptr() + prefix.size(2) * prefix.element_size()):
        return False
    begin = prefix.data_ptr()
    end = begin + prefix.size(0) * prefix.stride(0) * prefix.element_size()
    return end <= kvb.data_ptr() or kvb.data_ptr() + kvb.nbytes <= begin


def _prepare_kv(use, layer, qkv, kvw, cache, positions, kvb, loc):
    """Validate the coupled KV store and query rotation before either launch."""
    if not all(op in use for op in ("kvprep", "rope", "knorm", "kvstore", "bmm_kc")):
        return None
    if ((layer.q_lora_rank, layer.kv_lora_rank, layer.qk_rope_head_dim,
         getattr(layer, "qk_nope_head_dim", None), layer.num_local_heads, layer.qk_head_dim) != (1024, 512, 64, 192, 16, 256)
            or layer.w_kc.shape != (16, 192, 512) or layer.w_kc.dtype != torch.bfloat16
            or layer.w_kc.device != qkv.device or not kvb.is_contiguous()
            or layer.w_kc.is_neg() or not layer.w_kc.data_ptr() or layer.w_kc.data_ptr() % 16
            or kvb.ndim < 2 or kvb.shape[-1] != 656 or qkv.ndim != 2 or qkv.size(1) != 1600):
        return None
    from .kvprep import MlaKvPrep

    eps = float(layer.kv_a_layernorm.variance_epsilon)
    op = _kernel(("kvprep", eps), lambda: MlaKvPrep(eps))
    try:
        return op.prepare(qkv, kvw, cache, positions, kv_buffer=kvb.view(-1, 656), loc=loc)
    except (ValueError, PolyUnsupported):
        return None


def _contig(w):
    """Read current storage, including updates made between graph replays."""
    return w.contiguous()


def _kernel(key, make):
    key = (torch.cuda.current_stream(), key)
    if key not in _K:
        _K[key] = make()
    return _K[key]


def _note(op, used, why=None):
    if not used and os.environ.get("AIC_MLA_STRICT") == "1":
        raise RuntimeError(f"AIC_MLA_STRICT: the aic {op} does not cover this call: {why}")


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------
# adapters: each returns the aic result or None when the case is not covered (the caller then runs the model's op)

def _gemm(use, name, layer, x):
    if name not in use:
        return None
    from .projection import MlaProjectionAdapter

    out = _kernel("projections", MlaProjectionAdapter)(name, layer, x)
    _note(name, out is not None, None if out is not None else "unsupported projection or cold capture")
    return out


def _push_workspace(comm, group, route, rows, width):
    return push_workspace(_K, comm, group, route, rows, width)


def _qnorm(use, q, norm):
    if "qnorm" in use and q.dtype == torch.bfloat16 and q.dim() == 2 and q.shape[1] == 1024 and q.stride(1) == 1 and norm.weight.dtype == torch.bfloat16:
        from .norm_quant import RmsNormQuant

        op = _kernel(("qnorm", float(norm.variance_epsilon)), lambda: RmsNormQuant(1024, float(norm.variance_epsilon)))
        launch = try_bind(op, q, norm.weight)
        if launch is not None:
            _note("qnorm", True)
            return op.run(launch, q, norm.weight)
    if "qnorm" in use:
        _note("qnorm", False, "q shape/dtype")


def _knorm(use, x, ln):
    if "knorm" in use and x.dtype == torch.bfloat16 and x.dim() == 2 and x.shape[1] == 512 and x.stride(1) == 1 and ln.weight.dtype == torch.bfloat16:
        from .rms512 import Rmsnorm512

        op = _kernel(("knorm", float(ln.variance_epsilon)), lambda: Rmsnorm512(float(ln.variance_epsilon)))
        launch = try_bind(op, x, ln.weight)
        if launch is not None:
            _note("knorm", True)
            return op.run(launch, x, ln.weight)
    if "knorm" in use:
        _note("knorm", False, "latent shape/dtype")


def _rotate(use, ready, q, k, cache, positions, original):
    if "rope" in use and ready:
        from .mla_rope import Rope64

        op = _kernel("rope", Rope64)
        launch = try_bind(op, q, k, cache, positions)
        if launch is not None:
            _note("rope", True)
            op.run(launch, q, k, cache, positions)
            return q, k
    if "rope" in use:
        _note("rope", False, "unsupported rotary layout")
    return original(positions, q, k)


def _gate_quant(use, o, gate, original):
    if "gatequant" in use and o.is_contiguous() and gate.is_contiguous():
        from .sigmoid_gate_quant import SigmoidGateQuant

        op = _kernel("gq", SigmoidGateQuant)
        launch = try_bind(op, o, gate)
        if launch is not None:
            _note("gatequant", True)
            return op.run(launch, o, gate)
    if "gatequant" in use:
        _note("gatequant", False, "unsupported gate layout")
    return original(o, gate)


def _wk(use, x, lin):
    w = getattr(lin, "weight", None)
    if ("wk" in use and w is not None and getattr(lin, "bias", None) is None
            and x.ndim == 2 and supports_wk_rows(x.size(0))):
        from .wk_proj import WkProj

        op = _kernel("wk", WkProj)
        launch = try_bind(op, x, w)
        if launch is not None:
            out = op.run(launch, x, w)
            _note("wk", True)
            return out
    if "wk" in use:
        _note("wk", False, "M=%s, weight %s %s" % (x.shape[0], None if w is None else tuple(w.shape), None if w is None else w.dtype))


def _bcast(use, topk_indices):
    """`_broadcast_indexer_topk_from_rank0`: a no-op unless SGLANG_DSA_TOPK_BROADCAST=1; then rank 0's indices go to every rank over the push plane (bcast, indices XOR 0x80000000)."""
    from sglang.srt.environ import envs
    from sglang.srt.models import ernie55_low_latency_attention as L

    if "bcast" not in use or not envs.SGLANG_DSA_TOPK_BROADCAST.get():
        return L._broadcast_indexer_topk_from_rank0(topk_indices)
    from sglang.srt.distributed.parallel_state import get_attn_tp_group

    tp = L.get_tp_group()
    comm = tp.ca_comm
    if comm.world_size != 4 or get_attn_tp_group().world_size != 4:
        return L._broadcast_indexer_topk_from_rank0(topk_indices)
    enabled = (topk_indices is not None and topk_indices.ndim == 2 and valid_payload(
        topk_indices, (len(topk_indices), 2048), torch.int32, torch.cuda.current_stream().device))
    ws = _push_workspace(comm, tp.device_group, int(enabled), len(topk_indices) if enabled else 0, 2048)
    if enabled:
        from .bcast import TopkBroadcast

        _note("bcast", True)
        return _kernel(("bcast", ws), lambda: TopkBroadcast(ws))(topk_indices)
    if topk_indices is not None:
        _note("bcast", False, "topk %s %s" % (topk_indices.dtype, tuple(topk_indices.shape)))
    return L._broadcast_indexer_topk_from_rank0(topk_indices)


def _step_meta(self, backend, forward_batch, num_tokens, use, refresh):
    """`Ernie5_5LowLatencyMlaAttention._step_metadata` with the window rows and the indexer's lengths from mla_meta (one launch in place of the Triton append_window_to_topk, new_empty and the clamp).
    Refresh requests bypass the per-step metadata cache."""
    if "meta" not in use:
        return self._step_metadata(backend, forward_batch, num_tokens)
    import dataclasses

    from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend

    layer_id, meta = self.layer_id, backend.forward_metadata
    entry = self._step_cache.get(backend)
    fresh = entry is None or entry[0] is not forward_batch or entry[1] is not meta or layer_id <= entry[2]
    if not fresh and not refresh:
        return self._step_metadata(backend, forward_batch, num_tokens)
    seq, pt, rows, offs = meta.dsa_seqlens_expanded, meta.real_page_table, meta.token_to_batch_idx, meta.topk_indices_offset
    ragged = offs is not None
    pr = offs if ragged else rows
    ok = (hasattr(backend, "window") and getattr(backend, "_read_rows", None) is None and seq.dtype == torch.int32 and seq.is_contiguous() and pt.dtype == torch.int32 and pt.stride(1) == 1
          and (pr is None or (pr.dtype == torch.int32 and pr.is_contiguous() and pr.numel() >= seq.numel())) and (pr is not None or pt.shape[0] >= seq.numel()) and meta.page_size & (meta.page_size - 1) == 0
          and seq.numel() > 0 and num_tokens > 0)
    if not ok:
        _note("meta", False, "seq %s %s pt %s %s row map %s" % (seq.dtype, tuple(seq.shape), pt.dtype, tuple(pt.shape), None if pr is None else (pr.dtype, tuple(pr.shape))))
        return self._step_metadata(backend, forward_batch, num_tokens)
    from .mla_meta import WindowRows

    _note("meta", True)
    slots, lens, ilens = _kernel(("meta", backend.window, meta.page_size), lambda: WindowRows(backend.window, meta.page_size))(num_tokens, seq, pt, pr, ragged)
    base = DeepseekSparseAttnBackend.get_indexer_metadata(backend, layer_id, forward_batch)
    index_meta = dataclasses.replace(base, attn_metadata=dataclasses.replace(base.attn_metadata, dsa_seqlens_expanded=ilens))
    window_rows = (slots, lens)
    if not refresh:
        self._step_cache[backend] = (forward_batch, meta, layer_id, index_meta, window_rows)
    return index_meta, window_rows, True


def _prepare_indexer_q(original, use, indexer, iq, head_gate, scale, cs, positions):
    """Choose once at the original fused boundary, before launching any Q work."""
    q_run = None
    if ("qidx" in use and iq.dtype == torch.bfloat16 and tuple(iq.shape[1:]) == (64, 128) and head_gate.dtype == torch.bfloat16 and isinstance(cs, torch.Tensor) and cs.dtype == torch.float32 and positions.dtype == torch.int64
            and indexer.fused_indexer_hadamard and indexer.is_neox_style):
        from .indexer_q import IndexerQ

        op = _kernel(("qidx", float(scale)), lambda: IndexerQ(float(scale)))
        q_run = try_bind(op, iq, head_gate, cs, positions)
    if q_run is not None:
        _note("qidx", True)
        return q_run(iq, head_gate, cs, positions)
    if "qidx" in use:
        _note("qidx", False, "unsupported Q inputs, schedule or policy")
    return original(iq, head_gate, scale, cs, positions, hadamard=indexer.fused_indexer_hadamard,
                    neox_style=indexer.is_neox_style)


def _gate(self, use, q_quant, current_stream, tail=None, plan=None):
    stream = self._gate_stream
    stream.wait_stream(current_stream)
    for tensor in q_quant:
        tensor.record_stream(stream)
    with torch.cuda.stream(stream):
        if tail is not None:
            return tail.gate(q_quant[0], plan.weight, plan.sfb, q_quant[1])
        gate = _gemm(use, "gate", self.gate_proj, q_quant)
        return self.gate_proj(q_quant)[0] if gate is None else gate


def forward(self, positions, x, forward_batch, x_quant, use, *, tail=None, plans=None,
            state=None, observe=None):
    """Keep the split tail's early gate and the selected operators' late gate."""
    from sglang.srt.models import ernie55_low_latency_attention as L

    num_tokens = int(x.shape[0])
    backend = L.get_attn_backend()
    indexer = self.indexer
    current_stream = torch.cuda.current_stream()
    q_stream, k_stream = self._q_stream, self._k_stream
    k_stream.wait_stream(current_stream)
    with torch.cuda.stream(k_stream):
        kw = _wk(use, x, indexer.wk_weights_proj)
        if kw is None:
            kw = indexer.wk_weights_proj(x)[0]
        if observe is not None:
            observe("kw", kw)
        key, head_gate = kw.split([indexer.head_dim, indexer.n_heads], dim=-1)
        indexer._fused_k_prepare_and_store(key, positions, forward_batch, self.layer_id, L.act_quant)
        index_meta, window_rows, step_meta_fresh = _step_meta(self, backend, forward_batch, num_tokens, use, refresh=observe is not None)
        if observe is not None:
            observe("win_slots", window_rows[0])
            observe("win_lens", window_rows[1])
            observe("idx_lens", index_meta.attn_metadata.dsa_seqlens_expanded)
    qkv = _gemm(use, "qkv_a", self.fused_qkv_a_proj_with_mqa, x_quant)
    if qkv is None:
        qkv = self.fused_qkv_a_proj_with_mqa(x_quant)[0]
    if observe is not None:
        observe("qkv", qkv)
    q, latent = qkv.split([self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim], dim=-1)
    norm = self.q_a_layernorm
    q_quant = _qnorm(use, q, norm)
    if q_quant is None:
        q_quant = L.halops_rms_norm_quant(q, norm.weight, norm.variance_epsilon, False)
    if observe is not None:
        observe("q_quant_codes", q_quant[0])
        observe("q_quant_sf", q_quant[1])
    index_q = _gemm(use, "wq_b", indexer.wq_b, q_quant)
    if index_q is None:
        index_q = indexer.wq_b(q_quant)[0]
    if observe is not None:
        observe("index_q", index_q)
    index_q = index_q.view(-1, indexer.n_heads, indexer.head_dim)
    q_nope = x.new_empty((num_tokens, self.num_local_heads, self.kv_lora_rank), dtype=self.w_kc.dtype)
    cache = getattr(self.rotary_emb, "cos_sin_cache", None)
    if tail is None:
        kv = backend.kv_layers.read(self.attn_mqa.layer_id).key()
        kvb = kv.view(torch.uint8)
    loc = forward_batch.out_cache_loc
    kvw = getattr(self.kv_a_layernorm, "weight", None)
    rope_ok = (cache is not None and cache.dtype == torch.float32 and tuple(cache.shape[1:]) == (64,) and cache.is_contiguous()
               and positions.dtype == torch.int64 and positions.is_contiguous())
    late_bmm = "pmqa" in use and "bmm_kc" in use and os.environ.get("AIC_MLA_LATE_BMM", "1") == "1"
    pending_bmm = None
    q_stream.wait_stream(current_stream)
    with torch.cuda.stream(q_stream):
        if tail is not None:
            k_nope = self.kv_a_layernorm(latent[..., : self.kv_lora_rank]).unsqueeze(1)
        q_up = _gemm(use, "q_b", self.q_b_proj, q_quant)
        if q_up is None:
            q_up = self.q_b_proj(q_quant)[0]
        q_up = q_up.view(-1, self.num_local_heads, self.qk_head_dim)
        q_up_nope, q_pe, k_pe = self._split_q_nope_pe(q_up, latent)
        if observe is not None:
            observe("q_up", q_up, q_up_nope)
        # Resolve both launches on the actual projection views before the
        # first cache write. No launch is inside the admission error handler.
        from .mla_bmm import BmmKc

        prepared = None
        if (tail is None and rope_ok and "kvprep" in use
                and adapters.direct_kv_store(backend.kv_layers.layer(self.attn_mqa.layer_id),
                                             self.attn_mqa.layer_id, loc, kvb)):
            prepared = _prepare_kv(use, self, qkv, kvw, cache, positions, kvb, loc)
        rotation = None
        if prepared is not None and _query_suffix(q_up_nope, q_pe, kvb):
            kc = _kernel(("bmm_rope", 64), lambda: BmmKc(64))
            rotation = try_bind(kc, q_up_nope, _contig(self.w_kc), q_nope.transpose(0, 1),
                                (cache, positions, self.qk_nope_head_dim))
        fuse_qk = rotation is not None
        if fuse_qk:
            _note("knorm", True)
            _note("kvstore", True)
            _note("kvprep", True)
            _note("bmm_kc", True)
            _note("rope", True)
            launch, args = prepared
            launch(args)
            launch, args = rotation
            launch(args)
        else:
            if "kvprep" in use:
                _note("kvprep", False, "unsupported KV or KC rotation binding")
            if tail is None:
                k_nope = _knorm(use, latent[..., : self.kv_lora_rank], self.kv_a_layernorm)
                if k_nope is None:
                    k_nope = self.kv_a_layernorm(latent[..., : self.kv_lora_rank])
                k_nope = k_nope.unsqueeze(1)
            if observe is not None:
                observe("k_nope", k_nope)
            plain = None
            if "bmm_kc" in use and supports_sm100_decode(torch.cuda.get_device_capability()):
                kc = _kernel(("bmm", 64), lambda: BmmKc(64))
                plain = try_bind(kc, q_up_nope, _contig(self.w_kc), q_nope.transpose(0, 1))
                _note("bmm_kc", plain is not None, "unsupported KC binding" if plain is None else None)
            if plain is None:
                torch.bmm(q_up_nope.transpose(0, 1), self.w_kc, out=q_nope.transpose(0, 1))
            elif late_bmm:
                pending_bmm = plain
            else:
                launch, args = plain
                launch(args)
        if observe is not None:
            observe("q_nope", q_nope)
        if not fuse_qk:
            # The model rotary kernel also expects an aligned query pointer.
            if tail is None and q_pe.data_ptr() % 16:
                q_pe = q_pe.clone(memory_format=torch.contiguous_format)
            q_pe, k_pe = _rotate(use, rope_ok, q_pe, k_pe, cache, positions, self.rotary_emb)
        if observe is not None:
            observe("q_pe", q_pe)
        if not fuse_qk:
            if observe is not None:
                observe("k_pe", k_pe)
            backend.kv_layers.layer(self.attn_mqa.layer_id).store_mla(self.attn_mqa, forward_batch.out_cache_loc, k_nope, k_pe)
            if observe is not None:
                observe("kv_read", kvb)
    current_stream.wait_stream(k_stream)
    head_gate.record_stream(current_stream)
    if step_meta_fresh:
        index_meta.attn_metadata.dsa_seqlens_expanded.record_stream(current_stream)
        for t in window_rows:
            t.record_stream(current_stream)
    scale = indexer.softmax_scale * indexer.n_heads**-0.5
    iq = index_q.contiguous()
    cs = indexer._indexer_cos_sin_cache
    index_q_fp8, index_weights = _prepare_indexer_q(
        L.fused_q_indexer_rope_first_quant, use, indexer, iq, head_gate, scale, cs, positions)
    if observe is not None:
        observe("index_q_fp8", index_q_fp8)
        observe("index_w", index_weights)
    topk_indices = indexer._get_topk_paged(forward_batch, self.layer_id, index_q_fp8, index_weights, index_meta)
    topk_indices = L.maybe_capture_indexer_topk(self.layer_id, _bcast(use, topk_indices))
    if pending_bmm is not None:
        ev = state.pmqa_event
        if ev is not None:
            q_stream.wait_event(ev)
        else:
            q_stream.wait_stream(current_stream)
        with torch.cuda.stream(q_stream):
            launch, args = pending_bmm
            launch(args)
    current_stream.wait_stream(q_stream)
    q_pe.record_stream(current_stream)
    gate_stream = self._gate_stream
    if tail is not None:
        gate_plan, o_plan = plans
        gate = _gate(self, use, q_quant, current_stream, tail, gate_plan)
        kv = backend.kv_layers.read(self.attn_mqa.layer_id).key()
    window_slots, window_lengths = window_rows
    indices = topk_indices.to(torch.int32)
    metadata = (indices, index_meta.attn_metadata.dsa_seqlens_expanded, window_slots, window_lengths,
                self.attn_mqa.scaling)
    result = None
    if "partial" in use and kvb.ndim >= 2 and kvb.shape[-1] == 656 and kvb.is_contiguous():
        from .mla_core import MlaPartial

        op = _kernel("partial", MlaPartial)
        result = op.try_partial(q_nope, q_pe.contiguous(), kvb.view(-1, 656), *metadata)
    if "partial" in use:
        _note("partial", result is not None, "unsupported MLA partial" if result is None else None)
    if result is None:
        result = L.swapab_partial_mla(q_nope, q_pe, kv, *metadata)
    partial, maximum, sums, nt = result
    if observe is not None:
        observe("partial", partial)
        observe("maximum", maximum)
        observe("sums", sums)
    sink = self.learnable_sink_param.detach()
    attn = None
    if "combine" in use and 33 <= nt <= 64:
        from .mla_combine import CombineLocal

        op = _kernel("combine", CombineLocal)
        attn = op.try_combine(partial, maximum, sums, sink, nt)
    if "combine" in use:
        _note("combine", attn is not None, "nt %d" % nt if attn is None else None)
    if attn is None:
        attn = L.swapab_combine_local(partial, maximum, sums, sink, nt)
    if observe is not None:
        observe("attn", attn)
    if tail is None:
        # Overlap with the gather to avoid competing with partial for SMs.
        gate = _gate(self, use, q_quant, current_stream)
    tp_rank = L.get_parallel().attn_tp_rank
    n_local, num_heads = self.num_local_heads, self.num_heads
    mix_local = self._full_mix[tp_rank * n_local : (tp_rank + 1) * n_local]
    rows, head_dim = attn.shape[0], self.v_head_dim
    comm = L.get_tp_group().ca_comm
    # F7: bmm w_vc and the 4-rank head gather in one launch (vc_ag); o_local never lands in memory.
    fuse_vcag = ("vcag" in use and "bmm_vc" in use and "agpush" in use and tuple(self.w_vc.shape) == (16, 512, 256) and self.w_vc.dtype == torch.bfloat16
                 and valid_payload(attn, (rows, 16, 512), torch.bfloat16, torch.cuda.current_stream().device)
                 and head_dim == 256 and supports_bmm_rows(rows) and comm.world_size == 4 and num_heads == 4 * n_local)
    gather = ("agpush" in use and attn.dtype == torch.bfloat16 and head_dim in (128, 256)
              and comm.world_size == 4 and num_heads == 4 * n_local)
    if "agpush" in use and comm.world_size == 4:
        route = 3 if fuse_vcag else 2 if gather else 0
        ws = _push_workspace(comm, L.get_tp_group().device_group, route, rows, head_dim)
    if fuse_vcag:
        from .vc_ag import VcAg

        o_full = torch.empty((num_heads, rows, head_dim), dtype=torch.bfloat16, device=attn.device)
        _kernel(("vcag", ws), lambda: VcAg(ws))(attn, _contig(self.w_vc), o_full)
        _note("bmm_vc", True)
        _note("agpush", True)
        _note("vcag", True)
        if observe is not None:
            observe("o_full", o_full)
    else:
        if "vcag" in use:
            _note("vcag", False, "attn %s %s world %d" % (tuple(attn.shape), attn.dtype, comm.world_size))
        o_local = attn.new_empty((n_local, rows, head_dim))
        bound = None
        if "bmm_vc" in use and tuple(self.w_vc.shape) == (16, 512, 256) and attn.dtype == torch.bfloat16 and self.w_vc.dtype == torch.bfloat16 and supports_bmm_rows(rows):
            from .mla_bmm import BmmVc

            bound = try_bind(_kernel("bmm_vc", BmmVc), attn, _contig(self.w_vc), o_local)
        if bound is not None:
            launch, args = bound
            launch(args)
            _note("bmm_vc", True)
        else:
            if "bmm_vc" in use:
                _note("bmm_vc", False, "w_vc %s %s %s rows %d" % (tuple(self.w_vc.shape), tuple(self.w_vc.stride()), self.w_vc.dtype, rows))
            torch.bmm(attn.transpose(0, 1), self.w_vc, out=o_local)
        if observe is not None:
            observe("o_local", o_local)
        o_full = o_local.new_empty((num_heads, rows, head_dim))
        if gather:
            from aic.module.communication.agpush import AllGatherPush

            _kernel(("agpush", ws), lambda: AllGatherPush(ws))(o_local.view(-1, head_dim), o_full.view(-1, head_dim))
            _note("agpush", True)
        else:
            if "agpush" in use:
                _note("agpush", False, "world %d" % comm.world_size)
            L.all_gather_push(comm.obj, o_local.view(-1, head_dim), o_full.view(-1, head_dim))
        if observe is not None:
            observe("o_full", o_full)
    bound = None
    if "postmix" in use and tuple(mix_local.shape) == (16, 64) and o_full.dtype == torch.bfloat16 and mix_local.dtype == torch.bfloat16 and supports_bmm_rows(rows) and head_dim == 256:
        from .mla_bmm import PostmixBmm

        o3 = torch.empty(rows, n_local, head_dim, dtype=torch.bfloat16, device=o_full.device)
        bound = try_bind(_kernel("postmix", PostmixBmm), mix_local, o_full, o3)
    if bound is not None:
        launch, args = bound
        launch(args)
        _note("postmix", True)
        o = o3.flatten(1)
    else:
        if "postmix" in use:
            _note("postmix", False, "mix %s" % (tuple(mix_local.shape),))
        o = torch.matmul(mix_local, o_full.transpose(0, 1)).flatten(1)
    if observe is not None:
        observe("o_mix", o)
    current_stream.wait_stream(gate_stream)
    gate.record_stream(current_stream)
    if tail is not None:
        return tail.output(o, o_plan.weight, o_plan.sfb, gate=gate)
    og = _gate_quant(use, o, gate, L.halops_sigmoid_gate_mul_group_quant)
    if observe is not None:
        observe("o_gate_codes", og[0])
        observe("o_gate_sf", og[1])
    out = _gemm(use, "oproj", self.o_proj, og)
    if out is None:
        out = self.o_proj(og)[0]
    if observe is not None:
        observe("out", out)
        observe("gate", gate)
        observe("cache", kv, forward_batch.out_cache_loc, self.layer_id)
    return out


def _patched(use, indexer, metadata_cls, observe=None):
    return adapters.patched(use, indexer, metadata_cls, observe, _kernel, _note)


def forward_selected(self, positions, x, forward_batch, x_quant, use, *, observe=None):
    """Scope SGLang replacements to one call and return the model output."""
    from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import DSAIndexerMetadata

    with _patched(use, self.indexer, DSAIndexerMetadata, observe) as state:
        return forward(self, positions, x, forward_batch, x_quant, use, state=state, observe=observe)
