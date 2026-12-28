"""SGLang method adapters scoped to one MLA invocation."""
import contextlib
from dataclasses import dataclass

import torch

from aic.integration.scoped import original, override


@dataclass
class ForwardState:
    pmqa_event: torch.cuda.Event | None = None


def direct_kv_store(route, layer_id, loc, read_bytes):
    """Only bypass the ordinary, unsharded DSA byte store at the same address."""
    if (not isinstance(loc, torch.Tensor) or not getattr(route, "plain", False)
            or getattr(route, "view_layer_id", None) != layer_id):
        return False
    from sglang.srt.mem_cache import memory_pool as mp

    pool = getattr(route, "view", None)
    if (type(pool) not in (getattr(mp, "DSATokenToKVPool", None), getattr(mp, "MLATokenToKVPool", None))
            or not getattr(pool, "dsa_kv_cache_store_fp8", False)
            or getattr(pool, "kv_scale_ue8m0", True) or getattr(pool, "write_loc_is_dcp_resolved", True)
            or getattr(pool, "requires_physical_write_loc", True) or getattr(pool, "_write_loc_dcp_span", None) != 1):
        return False
    index = layer_id - pool.start_layer
    if not 0 <= index < len(pool.kv_buffer):
        return False
    dst = pool.kv_buffer[index]
    return (dst.device == read_bytes.device and dst.is_contiguous() and dst.nbytes == read_bytes.nbytes
            and dst.data_ptr() == read_bytes.data_ptr())


@contextlib.contextmanager
def patched(use, indexer, metadata_cls, observe, kernel, note):
    """the model-internal calls the aic operators stand in for: the index-K store, the KV row store, the paged logits and the top-k transform"""
    from sglang.srt.layers.attention.dsa import dsa_indexer as DI
    from sglang.srt.mem_cache import memory_pool as MP

    with contextlib.ExitStack() as stack:
        def patch(obj, name, new):
            stack.enter_context(override(obj, name, new))

        state = ForwardState()
        _install_adapters(use, indexer, metadata_cls, observe, DI, MP, patch, state, kernel, note)
        yield state


def _install_adapters(use, indexer, metadata_cls, observe, DI, MP, patch, state, kernel, note):
    from aic.module.mla.mla_decode import ColdCapture, try_bind
    from aic.core.errors import PolyUnsupported

    if "kstore" in use and hasattr(DI, "fused_k_indexer_norm_rope_store"):
        orig_k = original(DI, "fused_k_indexer_norm_rope_store")

        def kstore(key_raw, buf, loc, weight, bias, eps, cos_sin, positions, page_size, hadamard=True, neox_style=True, **kw):
            from aic.module.mla.indexer_k import IndexerKStore

            used = False
            if page_size == 64 and hadamard and neox_style and not kw:
                store = kernel(("kstore", float(eps)), lambda: IndexerKStore(float(eps), 64))
                used = store.try_store(key_raw, buf, loc, weight, bias, cos_sin, positions)
            if not used:
                note("kstore", False, "unsupported inputs or schedule")
                return orig_k(key_raw, buf, loc, weight, bias, eps, cos_sin, positions, page_size, hadamard=hadamard, neox_style=neox_style, **kw)
            note("kstore", True)

        patch(DI, "fused_k_indexer_norm_rope_store", kstore)
    if "kvstore" in use:
        orig_q = original(MP, "quantize_k_cache_separate")
        orig_s = original(MP, "set_mla_kv_buffer_triton")

        def quant(k_nope, k_rope, scale_ue8m0=False, **kw):
            if scale_ue8m0 or kw or k_nope.dtype != torch.bfloat16 or k_nope.shape[-1] != 512 or k_rope.shape[-1] != 64 or k_nope.dim() != 3 or k_nope.shape[1] != 1:
                note("kvstore", False, "quant args")
                return orig_q(k_nope, k_rope, scale_ue8m0=scale_ue8m0, **kw)
            from aic.module.mla.store_mla import KQuantSeparate

            op = kernel("kq", KQuantSeparate)
            result = op.try_quant(k_nope.squeeze(1), k_rope.squeeze(1))
            if result is None:
                note("kvstore", False, "quant binding")
                return orig_q(k_nope, k_rope, scale_ue8m0=scale_ue8m0, **kw)
            n, r = result
            note("kvstore", True)
            return n.unsqueeze(1), r.unsqueeze(1)

        def scatter(dst, loc, nope, rope, *a, **kw):
            if observe is not None:
                observe("kv_dst", dst)
            if (not a and not kw and dst.dtype == torch.uint8 and dst.is_contiguous()
                    and dst.numel() % 656 == 0 and nope.shape[-1] == 528 and rope.shape[-1] == 128
                    and loc.dtype in (torch.int32, torch.int64)):
                from aic.module.mla.store_mla import SetMlaKvBuffer

                op = kernel("ks", SetMlaKvBuffer)
                if op.try_scatter(dst.view(-1, 656), loc, nope.reshape(-1, 528), rope.reshape(-1, 128)):
                    return
            return orig_s(dst, loc, nope, rope, *a, **kw)

        patch(MP, "quantize_k_cache_separate", quant)
        # The DCP scatter translates global slots and must remain on the framework path.
        patch(MP, "set_mla_kv_buffer_triton", scatter)
    if "pmqa" in use:
        orig_p = original(indexer, "_paged_mqa_logits")

        def paged(q_fp8, kv_cache_fp8, weights, context_lens, block_table, schedule_metadata, max_len, clean_logits=False):
            B, nn = (q_fp8.shape[0], q_fp8.shape[1]) if q_fp8.dim() == 4 else (0, 0)
            ok = (not clean_logits and 1 <= B * nn <= 32 and 1 <= max_len <= 2**20
                  and block_table.ndim == 2 and block_table.size(0) == B and q_fp8.dim() == 4 and tuple(q_fp8.shape[2:]) == (64, 128) and q_fp8.is_contiguous() and kv_cache_fp8.dim() == 4 and tuple(kv_cache_fp8.shape[1:]) == (64, 1, 132)
                  and kv_cache_fp8.is_contiguous() and kv_cache_fp8.element_size() == 1 and weights.dtype == torch.float32 and weights.is_contiguous() and weights.shape[0] == B * nn and block_table.dtype == torch.int32
                  and block_table.stride(1) == 1 and context_lens.dtype == torch.int32 and context_lens.numel() == B * nn and max_len == block_table.shape[1] * 64)
            if not ok:
                note("pmqa", False, "q %s kv %s w %s ctx %s" % (tuple(q_fp8.shape), tuple(kv_cache_fp8.shape), tuple(weights.shape), tuple(context_lens.shape)))
                return orig_p(q_fp8, kv_cache_fp8, weights, context_lens, block_table, schedule_metadata, max_len, clean_logits=clean_logits)
            from aic.module.mla.pmqa import PagedMqaLogits

            # one query row per (request, draft position): the kernel's next_n = 1, the block table row repeated for the positions of a request
            bt = block_table if nn == 1 else block_table.unsqueeze(1).expand(B, nn, block_table.shape[1]).reshape(B * nn, block_table.shape[1])
            out = torch.empty(B * nn, max_len, dtype=torch.float32, device=q_fp8.device)
            bound = try_bind(kernel("pmqa", PagedMqaLogits), q_fp8.reshape(B * nn, 1, 64, 128),
                             kv_cache_fp8.view(torch.uint8), weights, context_lens.reshape(-1), bt, out)
            if bound is None:
                note("pmqa", False, "unsupported binding")
                return orig_p(q_fp8, kv_cache_fp8, weights, context_lens, block_table, schedule_metadata, max_len, clean_logits=clean_logits)
            launch, args, blobs = bound
            launch(args, blobs)
            note("pmqa", True)
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream())
            state.pmqa_event = ev          # bmm_kc waits for it (see mla_ops.forward)
            return out

        patch(indexer, "_paged_mqa_logits", paged)
    if observe is not None or "topk" in use:
        orig_t = original(metadata_cls, "topk_transform")
        ni, nl = getattr(indexer, "num_init_tokens", 0), getattr(indexer, "num_local_tokens", 0)

        pending_mask = None
        if "topk" in use and (ni or nl):
            orig_mask = original(indexer, "_mask_init_and_local_tokens")

            def mask(logits, lengths, row_starts=None):
                nonlocal pending_mask
                # Only the paged path can fold this scatter into TopkPaged.
                if row_starts is not None:
                    return orig_mask(logits, lengths, row_starts)
                pending_mask = logits, lengths
                return logits

            patch(indexer, "_mask_init_and_local_tokens", mask)

        def topk(self, logits, topk, ks=None, cu_seqlens_q=None, ke_offset=None, batch_idx_list=None, topk_indices_offset_override=None):
            nonlocal pending_mask
            from aic.module.mla.paged_topk import TopkPaged

            deferred, pending_mask = pending_mask, None
            am = self.attn_metadata
            lengths = ke_offset if ke_offset is not None else self.get_seqlens_expanded()
            if observe is not None:
                observe("logits", logits, lengths)
            ok = ("topk" in use and topk == 2048 and ks is None and cu_seqlens_q is None and ke_offset is None and batch_idx_list is None and topk_indices_offset_override is None
                  and (not (ni or nl) or (deferred is not None and deferred[0] is logits))
                  and am.page_size == 64 and int(self.topk_transform_method) == 1)
            if ok:
                op = kernel(("topk", ni, nl), lambda: TopkPaged(ni, nl))
                try:
                    bound = op.try_bind(logits, lengths, am.real_page_table)
                    ok = bound is not None
                except (ColdCapture, PolyUnsupported):
                    ok = False
            if not ok:
                if "topk" in use:
                    note("topk", False, "logits %s" % (tuple(logits.shape),))
                    if deferred is not None:
                        orig_mask(*deferred)
                return orig_t(self, logits, topk, ks=ks, cu_seqlens_q=cu_seqlens_q, ke_offset=ke_offset, batch_idx_list=batch_idx_list, topk_indices_offset_override=topk_indices_offset_override)
            note("topk", True)
            return op.launch(*bound)

        patch(metadata_cls, "topk_transform", topk)
