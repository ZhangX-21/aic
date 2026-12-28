"""Opt-in ERNIE 5.5 MLA decode for the module_attention FX pass.

MlaTail splits Gate and output across the model's existing streams.
AIC_MLA_OPS selects individual replacements in the same forward.
"""
import os
from weakref import WeakKeyDictionary

import torch

from .projection import MlaTail
from aic.core.errors import PolyUnsupported

_TAILS = {}
_WARM_OPS = WeakKeyDictionary()


def is_mla(attn):
    from sglang.srt.models.ernie55_low_latency_attention import Ernie5_5LowLatencyMlaAttention

    return isinstance(attn, Ernie5_5LowLatencyMlaAttention)


def resolve_mla(module_id):
    """Use the same registry as SGLang's module_attention."""
    from sglang.srt.layers.quantization.halops_custom_ops import _MODULES

    attn = _MODULES.get(module_id)
    return attn if is_mla(attn) else None


def _plans_for(attn, device):
    from sglang.srt.layers.quantization.ernie55_low_latency_gemm import Ernie5_5LowLatencyGemm as G

    plans = []
    for layer, k in ((attn.gate_proj, 1024), (attn.o_proj, 4096)):
        plan = getattr(layer, G.PLAN_ATTR, None)
        if not isinstance(plan, G) or getattr(layer, "bias", None) is not None:
            return None
        for t, shape, dtype in ((plan.weight, (4096, k), torch.float8_e4m3fn),
                                (plan.sfb, (4096, k // 32), torch.uint8)):
            if (not isinstance(t, torch.Tensor) or t.device != device or t.shape != shape or t.dtype != dtype or not t.is_contiguous()
                    or t.is_neg() or not t.data_ptr() or t.data_ptr() % 16):
                return None
        plans.append(plan)
    return plans


def aic_mla_attention(attn, fallback, x, positions, x_quant, x_quant_sf, defer_all_reduce):
    """Decide on fallback before any cache writes. Never retry a partial forward."""
    from sglang.srt.model_executor.runner_utils.forward_batch import get_forward_batch
    from sglang.srt.models import ernie55_low_latency_attention as L

    if (not defer_all_reduce or not getattr(attn, "_enabled", False)
            or x.ndim != 2 or not 1 <= len(x) <= 8 or x.shape[1] != 4096
            or x_quant is None or x_quant_sf is None
            or x_quant.shape != x.shape or x_quant.dtype != torch.float8_e4m3fn
            or x_quant_sf.shape != (len(x), 128) or x_quant_sf.dtype != torch.uint8
            or positions.shape != (len(x),) or positions.dtype != torch.int64
            or any(t.device != x.device or not t.is_contiguous() or t.is_neg()
                   for t in (x, positions, x_quant, x_quant_sf))
            or any(t.data_ptr() % 16 for t in (x_quant, x_quant_sf))
            or any(stream is None or stream.device != x.device
                   for stream in (attn._q_stream, attn._k_stream, attn._gate_stream))):
        return fallback()
    from . import mla_ops

    ops = mla_ops.selected_ops()
    fb = get_forward_batch()
    if not attn._use_low_latency(x, fb):
        return fallback()
    if ops:
        warm_key = (torch.cuda.current_stream(), attn._q_stream, attn._k_stream, attn._gate_stream,
                    len(x), ops, os.getenv("AIC_CHIP"), os.getenv("AIC_EB_INDEXER_POLICY"))
        if torch.cuda.is_current_stream_capturing() and warm_key not in _WARM_OPS.get(attn, ()):
            return fallback()
    else:
        # Only MlaTail reads both plans directly. Selected projections
        # check their own bindings and otherwise call the original layer.
        plans = _plans_for(attn, x.device)
        if plans is None:
            return fallback()
        key = x.device, len(x)
        if key not in _TAILS:
            if torch.cuda.is_current_stream_capturing():
                return fallback()
            try:
                _TAILS[key] = MlaTail(len(x))
            except PolyUnsupported:
                return fallback()
    with L.get_attn_backend().mla_layer_context():
        if ops:
            out = mla_ops.forward_selected(attn, positions, x, fb, (x_quant, x_quant_sf), ops)
            _WARM_OPS.setdefault(attn, set()).add(warm_key)
            return out
        return mla_ops.forward(attn, positions, x, fb, (x_quant, x_quant_sf), (), tail=_TAILS[key], plans=plans)
