"""In-memory comparison helpers for MLA dispatch tests."""
from contextlib import contextmanager
import os

import torch

from aic.integration.scoped import original, override
from aic.module.mla import mla_ops

TAPS = ("qkv", "index_q", "q_up", "gate", "q_quant_codes", "q_quant_sf", "kw", "k_nope", "q_up_nope", "q_nope", "q_pe", "k_pe", "index_q_fp8", "index_w", "logits", "topk", "topk_sorted", "partial", "maximum", "sums", "attn", "o_local",
        "o_full", "o_mix", "o_gate_codes", "o_gate_sf", "kv_rows", "ik_data", "ik_scale", "out", "win_slots", "win_lens", "idx_lens")
STATS = {}               # op -> [times used, times the model's op ran instead (not covered), reason of the last fallback]


def _flat_bytes(t):
    return t.contiguous().reshape(-1).view(torch.uint8)


def _compare(row, name, a, b, counts):
    i = TAPS.index(name)
    if a is None or b is None or a.shape != b.shape or a.dtype != b.dtype:
        counts["skipped"][row, i] += 1
        return
    if not a.numel():
        return
    ba, bb = _flat_bytes(a), _flat_bytes(b)
    counts["ndiff"][row, i] += (ba != bb).sum()
    counts["ntot"][row, i] += ba.numel()
    if a.dtype in (torch.float32, torch.bfloat16, torch.float16):
        d = (a.float() - b.float()).abs()
        d = torch.nan_to_num(d, nan=1e30, posinf=1e30)
        counts["maxabs"][row, i] = torch.maximum(counts["maxabs"][row, i], d.max())


def _compare_taps(row, ta, tb, counts):
    for name in TAPS:
        if name in ta or name in tb:
            _compare(row, name, ta.get(name), tb.get(name), counts)


@contextmanager
def track_stats():
    """Count dispatch decisions only within this test's dynamic scope."""
    check = original(mla_ops, "_note")

    def note(op, used, why=None):
        check(op, used, why)
        stats = STATS.setdefault(op, [0, 0, ""])
        stats[0 if used else 1] += 1
        if why:
            stats[2] = why

    with override(mla_ops, "_note", note):
        yield


def record_qkv(taps, qkv):
    # The original RoPE updates k_pe in place.
    taps["qkv"] = qkv.clone()


def record_q_up(taps, q_up, q_up_nope):
    taps["q_up"] = q_up
    taps["q_up_nope"] = q_up_nope.contiguous()


def record_topk(taps, indices):
    taps["topk"] = indices
    taps["topk_sorted"] = torch.sort(indices, dim=1).values


def around_forward(ops, run, counts):
    """Compare against the model or run the selected path once for timing."""
    def around(original, self, positions, x, forward_batch, x_quant):
        mode = os.environ.get("AIC_MLA_SHADOW")
        args = (self, positions, x, forward_batch, x_quant)
        if mode not in ("1", "2"):
            return original(*args)
        with track_stats():
            if mode == "2":
                result = run(*args, ops)[0]
            else:
                baseline, expected = run(*args, (), record=True)
                _, actual = run(*args, ops, fixed_topk=expected["topk"], record=True)
                # Compare before the original can reuse the graph pool.
                _compare_taps(0, actual, expected, counts)
                result = original(*args)
                _compare(1, "out", baseline, result, counts)
        counts["calls"] += 1
        return result

    return around
