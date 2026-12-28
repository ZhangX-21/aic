"""Opt-in SGLang C128 adapter. Dispatch within the active context."""

import os
from functools import partial

from aic.integration.scoped import original, override

import torch

from aic.module.hca.c128 import C128, NormRopeStore, UnsupportedBuffer

_C128 = C128()
_NRS = {}


def _c128_forward(orig, kv_score_buffer, kv_score_input, ape, plan, *, head_dim, compress_ratio, out=None, is_online=False):
    """compress_forward on aic.module.hca.c128.C128 for the HCA case (prefill plan, ratio 128, head_dim 512, all fp32, not online), else sglang's."""
    f32 = torch.float32
    ok = (kv_score_input.is_cuda and plan.compress_ratio == 128 and not is_online and out is None
          and compress_ratio == 128 and head_dim == 512 and not plan.is_decode and kv_score_buffer.dtype == f32
          and kv_score_input.dtype == f32 and ape.dtype == f32 and kv_score_buffer.is_contiguous() and kv_score_input.is_contiguous() and ape.is_contiguous()
          and tuple(ape.shape) == (128, 512) and kv_score_input.ndim == 2
          and max(len(plan.plan_c), len(plan.plan_w)) <= 65535)
    if ok:
        key = (plan.plan_c.shape[0], plan.plan_w.shape[0])
        if _C128.cache_key(*key) in _C128.cache or not torch.cuda.is_current_stream_capturing():
            try:
                return _C128(kv_score_buffer, kv_score_input, ape, plan.plan_c, plan.plan_w)
            except UnsupportedBuffer:
                pass
    return orig(kv_score_buffer, kv_score_input, ape, plan, head_dim=head_dim, compress_ratio=compress_ratio, out=out, is_online=is_online)


def _nrs_store(orig, kv, plan, *, norm_weight, norm_eps, freq_cis, out_loc, kvcache, page_size, **options):
    flags = {"use_fp4", "bf16_store", "fp8_2buff"}
    unused = {"kvcache_scale", "rope_cache", "fp4_k_write_metadata", "kvcache_rope"}
    supported = (not plan.is_decode and plan.compress_ratio == 128 and page_size == 2
                 and not options.keys() - flags - unused
                 and not any(options.get(flag) for flag in flags)
                 and all(options.get(key) is None for key in unused)
                 and freq_cis.dtype == torch.complex64 and freq_cis.ndim == 2
                 and freq_cis.is_contiguous() and not freq_cis.is_conj()
                 and kv.ndim == 2 and kv.is_cuda and 0 < norm_eps <= 1)
    if supported:
        key = (float(norm_eps), 1)
        kernel = _NRS.get(key)
        if not torch.cuda.is_current_stream_capturing():
            if kernel is None:
                kernel = _NRS[key] = NormRopeStore(*key)
        elif kernel is not None and kernel.cache_key(len(kv)) not in kernel.cache:
            kernel = None
        if kernel is not None:
            try:
                return kernel(kv, plan.plan_c, norm_weight, torch.view_as_real(freq_cis).flatten(-2), out_loc, kvcache)
            except UnsupportedBuffer:
                pass
    return orig(kv, plan, norm_weight=norm_weight, norm_eps=norm_eps, freq_cis=freq_cis,
                out_loc=out_loc, kvcache=kvcache, page_size=page_size, **options)


def c128_scope():
    """Context manager: while active, compressor_v2's compress_forward and compress_norm_rope_store run the aic kernels (AIC_HCA_C128=1), else a no-op."""
    import contextlib

    if os.environ.get("AIC_HCA_C128", "0") != "1":
        return contextlib.nullcontext()
    from sglang.srt.layers.attention.dsv4 import compressor_v2 as cv2

    @contextlib.contextmanager
    def scope():
        forward = partial(_c128_forward, original(cv2, "compress_forward"))
        store = partial(_nrs_store, original(cv2, "compress_norm_rope_store"))
        with override(cv2, "compress_forward", forward), override(cv2, "compress_norm_rope_store", store):
            yield

    return scope()
