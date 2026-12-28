"""Opt-in TP4 HCA attention with native Gate and WoB projections."""
import os
from dataclasses import dataclass
from typing import Callable

import torch

from aic.module.runtime import ColdCapture
from .hca_split import HcaSplit
from .qkv_prep import QkvPrep
from .projection import Gate, QUp, WoB
from aic.sched.nvgpu.sm100.hca.projection import supports_query_budget
from aic.core.errors import PolyUnsupported

_resolver = None
_kernels = {}
_queries = {}


def query_projection(rows, sms):
    """Keep the library plan on a cold capture or a different SM budget."""
    device = torch.cuda.current_device()
    if (os.getenv("AIC_HCA_QUP") != "1"
            or not supports_query_budget(sms, torch.cuda.get_device_properties(device).multi_processor_count)):
        return None
    key = device, rows
    if key not in _queries:
        if torch.cuda.is_current_stream_capturing():
            return None
        _queries[key] = QUp(rows)
    return _queries[key]


def project_query(plan, prequant, sms, kernel):
    """Use this call's weights. The upstream prep owns the activation buffers."""
    if kernel is None:
        return plan.run(prequant, sms)
    codes, scales = prequant
    return kernel(codes.view(kernel.rows, -1), plan.weight, plan.sfb, scales.view(kernel.rows, -1))


class HcaOutput:
    """Optional stream-local postmix and WoA plans. Construct outside capture."""

    def __init__(self, rows, *, weight_capacity=16):
        """Reserve capacity for all distinct WoA weights used in one capture."""
        from .hca_postmix import PostmixQuant
        from .woa import WoA

        self.postmix = PostmixQuant(groups=8, group_major=True)
        self.woa = WoA(rows, weight_capacity=weight_capacity)

    def prepare(self, b, positions):
        # _ready has validated the model weights and shapes. Resolve the current
        # weight pointer each time because the binding can change across layers.
        if (len(positions) != self.woa.problem.tokens or self.woa.stream != torch.cuda.current_stream()
                or any(t.data_ptr() % 16 for t in (positions, b.freqs, b.mix))):
            return False
        self.postmix.warmup(len(positions), len(b.freqs))
        self.woa._weight_map(b.wo_a)
        return True

    def __call__(self, values, b, positions):
        codes, scales = self.postmix(values, b.mix, b.freqs, positions)
        return self.woa.project_postmix(codes, scales, b.wo_a, b.wo_a_scales)


@dataclass(frozen=True)
class HcaTailBinding:
    """Integration-owned snapshot for this call. Never cached by module ID."""
    enabled: bool
    tp_size: int
    layer_id: int
    batch: object
    compressor: object
    compressor_stream: torch.cuda.Stream
    gate_stream: torch.cuda.Stream
    sync: torch.Tensor
    sink: torch.Tensor
    wqkv: Callable
    query: object
    query_sms: int
    gate: object
    wob: object
    q_norm: torch.Tensor
    q_eps: float
    kv_norm: torch.Tensor
    eps: float
    freqs: torch.Tensor
    mix: torch.Tensor
    wo_a: torch.Tensor
    wo_a_scales: torch.Tensor
    output: HcaOutput | None = None
    qkv: QkvPrep | None = None
    # Install on all ranks only after agreeing on geometry, streams and warmup.
    split: HcaSplit | None = None


def set_hca_module_resolver(resolver):
    """Install lookup(module_id, x) returning HcaTailBinding or None on every rank."""
    global _resolver
    if resolver is not None and not callable(resolver):
        raise TypeError("expected a callable or None")
    _resolver = resolver


def projections(rows):
    """Cache launchers only. Model weights are resolved on each call."""
    key = torch.cuda.current_device(), rows
    if key not in _kernels:
        if torch.cuda.is_current_stream_capturing():
            return None
        _kernels[key] = Gate(rows), WoB(rows)
    return _kernels[key]


def _valid(plan, n, k, device):
    if not all(isinstance(getattr(plan, attr, None), torch.Tensor) for attr in ("weight", "sfb")):
        return False
    for tensor, shape, dtype in ((plan.weight, (n, k), torch.float8_e4m3fn),
                                 (plan.sfb, (n, k // 32), torch.uint8)):
        if (tensor.shape != shape or tensor.dtype != dtype or tensor.device != device
                or not tensor.is_contiguous() or tensor.is_neg() or not tensor.data_ptr()
                or tensor.data_ptr() % 16):
            return False
    return True


def _ready(b, x, positions, quant):
    if not isinstance(b, HcaTailBinding) or b.enabled is not True or b.tp_size != 4:
        return False
    if any(not isinstance(t, torch.Tensor) for t in (b.freqs, b.sink, b.mix, b.q_norm, b.kv_norm, b.wo_a, b.wo_a_scales)):
        return False
    mode = getattr(b.batch, "forward_mode", None)
    if (not callable(getattr(mode, "is_decode", None)) or not callable(getattr(mode, "is_target_verify", None))
            or not (mode.is_decode() or mode.is_target_verify())
            or type(getattr(b.batch, "batch_size", None)) is not int):
        return False
    device = x.device
    streams = (b.compressor_stream, b.gate_stream)
    if any(not isinstance(stream, torch.cuda.Stream) or stream.device != device for stream in streams):
        return False
    if len({torch.cuda.current_stream(), *streams}) != 3:
        return False
    if (not callable(b.wqkv) or not callable(getattr(b.query, "run", None)) or b.compressor is None
            or type(b.layer_id) is not int or type(b.query_sms) is not int
            or any(type(v) not in (int, float) for v in (b.eps, b.q_eps))
            or b.batch.batch_size <= 0 or len(x) % b.batch.batch_size or b.layer_id < 0
            or not 0 < b.query_sms <= torch.cuda.get_device_properties(device).multi_processor_count
            or not 0 < b.eps <= 1 or not 0 < b.q_eps <= 1):
        return False
    if not (_valid(b.gate, 2048, 1024, device) and _valid(b.wob, 4096, 2048, device)
            and _valid(b.query, 8192, 1024, device)):
        return False
    sync = b.sync
    if not isinstance(sync, torch.Tensor) or sync.ndim != 1 or sync.dtype != torch.int32 or len(sync) < 8 + len(x) or sync.data_ptr() % 8:
        return False
    if (positions.shape != (len(x),) or positions.dtype != torch.int64
            or b.sink.shape != (16,) or b.sink.dtype != torch.float32
            or b.freqs.ndim != 2 or not len(b.freqs) or b.freqs.shape[1] != 64 or b.freqs.dtype != torch.float32
            or b.mix.shape != (64, 64) or b.mix.dtype != torch.bfloat16
            or b.q_norm.shape != (1024,) or b.kv_norm.shape != (512,)
            or b.q_norm.dtype != torch.bfloat16 or b.kv_norm.dtype != torch.bfloat16
            or b.wo_a.shape != (2048, 4096) or b.wo_a.dtype != torch.float8_e4m3fn
            or b.wo_a_scales.shape != (2048, 128) or b.wo_a_scales.dtype != torch.uint8):
        return False
    if sync.device != device or not sync.is_contiguous() or sync.is_neg() or not sync.data_ptr():
        return False
    if quant is not None and (quant[0].shape != x.shape or quant[0].dtype != torch.float8_e4m3fn
                              or quant[1].shape != (len(x), 128) or quant[1].dtype != torch.uint8):
        return False
    # HALOps builds TMA descriptors for both the FP8 matrix and its SfAtom scales.
    # Contiguous byte tensors can still start at a misaligned storage offset.
    if b.wo_a.data_ptr() % 16 or b.wo_a_scales.data_ptr() % 16:
        return False
    inputs = (x, positions, b.sink, b.freqs, b.mix, b.q_norm, b.kv_norm, b.wo_a, b.wo_a_scales,
              b.query.weight, b.query.sfb, b.gate.weight, b.gate.sfb, b.wob.weight, b.wob.sfb)
    start = sync.data_ptr()
    for tensor in inputs + (quant or ()):
        if (tensor.device != device or not tensor.is_contiguous() or tensor.is_neg()
                or not tensor.data_ptr() or tensor.data_ptr() % tensor.element_size()):
            return False
        if tensor.data_ptr() < start + sync.nbytes and start < tensor.data_ptr() + tensor.nbytes:
            return False
    return True


def aic_module_attention(x, positions, x_quant, x_quant_sf, module_id, out_dim, defer_all_reduce=True):
    """Resolve before cache writes. Never retry a partially executed attention call."""
    args = (x, positions, x_quant, x_quant_sf, module_id, out_dim, defer_all_reduce)
    original = torch.ops.sglang.module_attention.default
    if (not defer_all_reduce
            or not x.is_cuda or x.ndim != 2 or x.shape[1] != 4096 or not 1 <= len(x) <= 8
            or x.dtype != torch.bfloat16 or out_dim != 4096 or x.device.index != torch.cuda.current_device()
            or torch.cuda.get_device_capability() != (10, 0) or (x_quant is None) != (x_quant_sf is None)):
        return original(*args)
    if os.getenv("AIC_MLA_TAIL") == "1":
        from aic.module.mla import aic_mla_attention, resolve_mla

        attn = resolve_mla(module_id)
        if attn is not None:
            return aic_mla_attention(attn, lambda: original(*args), x, positions, x_quant, x_quant_sf, defer_all_reduce)
    if _resolver is None or os.getenv("AIC_HCA_TAIL") != "1":
        return original(*args)
    quant = None if x_quant is None else (x_quant, x_quant_sf)
    try:
        binding = _resolver(module_id, x)
        ready = _ready(binding, x, positions, quant)
        if ready and binding.output is not None:
            ready = type(binding.output) is HcaOutput and binding.output.prepare(binding, positions)
        prepared = None
        if ready and binding.split is not None:
            prepared = _prepare_split(binding, x, positions, quant)
    except (LookupError, ValueError, PolyUnsupported, ColdCapture):
        ready = False
    if not ready:
        return original(*args)
    try:
        kernels = projections(len(x))
        query = query_projection(len(x), binding.query_sms) if kernels is not None else None
    except PolyUnsupported:
        return original(*args)
    if kernels is None:
        return original(*args)
    return _forward(binding, x, positions, quant, kernels, query, prepared)


def prepare_qkv(b, x, positions, loc, cache, page_size, original):
    """Choose once after WQKV. Positions and unique live slots are model metadata."""
    op = b.qkv
    if (type(op) is QkvPrep and page_size == op.page_size and op.hidden == 1024
            and op.eps == (b.q_eps, b.eps) and x.ndim == 2 and len(x) == len(positions)):
        args = x, b.q_norm, b.kv_norm, b.freqs, positions, loc, cache
        try:
            launch = op._bind(*args)
        except (ValueError, PolyUnsupported, ColdCapture):
            # Unsupported layouts and cold graph capture can use the model op.
            pass
        else:
            return op._run(launch, *args)
    return original(x, b.q_norm, b.q_eps, b.kv_norm, b.eps, b.freqs, positions, loc, cache, page_size, 1024)


def _prepare_split(b, x, positions, quant):
    """Resolve stable cache views and indices before either stream writes."""
    from sglang.srt.models import ernie55_low_latency_attention as L

    if type(b.split) is not HcaSplit or len(x) != 6 or b.batch.batch_size != 1:
        raise ValueError("unsupported split binding")
    backend, pool = L.get_attn_backend(), L.get_token_to_kv_pool()
    core = backend.forward_metadata.core_attn_metadata
    layer = b.layer_id
    pages = (pool.get_swa_key_page_size(), pool.get_extra_key_page_size(layer),
             pool.get_swa_key_bytes_per_token(), pool.get_extra_key_bytes_per_token(layer))
    protected = (x, b.mix, b.q_norm, b.kv_norm, b.wo_a, b.wo_a_scales,
                 b.query.weight, b.query.sfb, b.gate.weight, b.gate.sfb, b.wob.weight, b.wob.sfb,
                 pool.get_swa_raw_buffer(layer), backend.get_swa_out_cache_loc(b.batch), *(quant or ()))
    return b.split.prepare(
        pool.get_swa_key_buffer_radix(layer), pool.get_extra_key_buffer(layer),
        core.swa_page_indices, core.swa_topk_lengths, core.sparse_page_indices(128),
        core.sparse_topk_lengths(128), b.freqs, positions, b.sink, b.sync,
        side=b.compressor_stream, layout=pool.get_swa_key_layout(), scale=backend.softmax_scale,
        eps=b.eps, tokens_per_req=len(x) // b.batch.batch_size, pages=pages, protected=protected)


def _forward(b, x, positions, x_quant, gemms, query, prepared):
    from sglang.srt.models import ernie55_low_latency_attention as L

    gate_gemm, wob_gemm = gemms
    attn_backend = L.get_attn_backend()
    pool = L.get_token_to_kv_pool()
    num_tokens = len(x)
    freqs, gate_plan, wob_plan = b.freqs, b.gate, b.wob
    current_stream = torch.cuda.current_stream()
    stream_compressor = b.compressor_stream
    gate_stream = b.gate_stream
    stream_compressor.wait_stream(current_stream)
    qkv_a, _ = b.wqkv(x_quant if x_quant is not None else x)
    prequant = prepare_qkv(b, qkv_a, positions, attn_backend.get_swa_out_cache_loc(b.batch),
                           pool.get_swa_raw_buffer(b.layer_id), pool.swa_kv_pool.page_size, L.hca_qkv_prep)
    from aic.integration.sglang.c128_adapter import c128_scope

    with torch.cuda.stream(stream_compressor), c128_scope():
        attn_backend.forward_core_compressor(x, b.batch, b.layer_id, b.compressor)
    q16 = project_query(b.query, prequant, b.query_sms, query).view(num_tokens, 16, 512)

    def after_first():
        partial_done = current_stream.record_event()

        gate_stream.wait_event(partial_done)
        for t in prequant:
            t.record_stream(gate_stream)
        with torch.cuda.stream(gate_stream):
            q8, sf = prequant[0].reshape(num_tokens, -1), prequant[1].reshape(num_tokens, -1)
            gate = gate_gemm(q8, gate_plan.weight, gate_plan.sfb, sf)
        return gate

    if prepared is not None:
        o_global, gate = b.split.run(q16, prepared, b.sink, b.sync, after_first)
    else:
        core = attn_backend.forward_metadata.core_attn_metadata
        swa_cache = pool.get_swa_key_buffer_radix(b.layer_id)
        swa_page = pool.get_swa_key_page_size()
        swa_bytes = pool.get_swa_key_bytes_per_token()
        extra_cache = pool.get_extra_key_buffer(b.layer_id)
        extra_page = pool.get_extra_key_page_size(b.layer_id)
        extra_bytes = pool.get_extra_key_bytes_per_token(b.layer_id)
        extra_indices = core.sparse_page_indices(128)
        extra_lengths = core.sparse_topk_lengths(128)
        tokens_per_req = num_tokens // b.batch.batch_size
        partial_args = dict(
            extra_kv=extra_cache[:, : extra_page * extra_bytes].view(extra_cache.shape[0], extra_page, extra_bytes),
            extra_indices=extra_indices,
            extra_lengths=extra_lengths,
            kv_layout=pool.get_swa_key_layout(),
            freqs=freqs,
            positions=positions,
            q_eps=b.eps,
            tokens_per_req=tokens_per_req,
            compress_ratio=128,
        )
        swa_args = (
            q16,
            swa_cache[:, : swa_page * swa_bytes].view(swa_cache.shape[0], swa_page, swa_bytes),
            core.swa_page_indices,
            core.swa_topk_lengths,
            attn_backend.softmax_scale,
        )
        q_ready = current_stream.record_event()
        partial, maximum, sums, nt = L.swapab_partial(*swa_args, tile_mode=1, **partial_args)
        gate = after_first()
        sync = b.sync
        stream_compressor.wait_event(q_ready)
        with torch.cuda.stream(stream_compressor):
            L.swapab_partial(*swa_args, tile_mode=2, out=(partial, maximum, sums), late_sync=sync, **partial_args)
        for t in (q16, partial, maximum, sums):
            t.record_stream(stream_compressor)
        late_sync = (sync, extra_lengths, positions, tokens_per_req, 128)

        o_global = L.swapab_combine_push(
            L.get_tp_group().ca_comm, partial, maximum, sums, b.sink, nt, late_sync
        )

    if b.output is not None:
        o = b.output(o_global, b, positions)
    else:
        o_fp8, o_sf = L.halops_vha_postmix_quant(o_global, b.mix, freqs, positions, groups=8)
        o = torch.empty((num_tokens, 2 * 1024), dtype=torch.bfloat16, device=x.device)
        L.halops_batch_gemm(o_fp8[:2], b.wo_a.view(2, 1024, -1),
                            o_sf, b.wo_a_scales, o, gemm_mode=L.HALOPS_MODE)

    current_stream.wait_stream(stream_compressor)
    current_stream.wait_stream(gate_stream)
    gate.record_stream(current_stream)
    return wob_gemm(o, wob_plan.weight, wob_plan.sfb, gate=gate)
