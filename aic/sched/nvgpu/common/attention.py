"""Split-KV work distribution and shared row footprint for NVIDIA MMA."""

from aic.sched.ir import attention_mma
from aic.sched.nvgpu.target import NvidiaTarget, resolve_chip
from aic.sched.strategy import TilingMode, tiling_mode


KV_ROWS = 32
PADDED_ROW_BYTES = 576 * 2 + 16
SCORE_STRIDE = KV_ROWS + 4


def shared_bytes(heads, stages):
    """Padded Q rows, FP32 scores and the pipeline of padded KV rows."""
    return (heads + stages * KV_ROWS) * PADDED_ROW_BYTES + heads * SCORE_STRIDE * 4


def fits_shared_memory(heads, stages, chip):
    target = NvidiaTarget(resolve_chip(chip))
    profile = target.profile
    return shared_bytes(heads, stages) <= profile.shared_per_block


def select_attention(B, H, S, *, sms, bs=KV_ROWS):
    """(heads per CTA, kv stages, splits) of the fused split-KV attention kernel (sched.attention).
    One CTA fits per SM (shared memory: the Q block plus the kv stages), so the CTA count should fill whole waves of
    `sms`: two waves when the batch offers enough CTAs, one otherwise (measured on A100, docs/DESIGN.md M2.25).
    Four head tiles per CTA keep 75 KB of Q resident and leave room for two kv stages only."""
    nmt = min(4, H // 16)
    stages = 2 if nmt == 4 else 3
    ntiles = S // bs
    base = B * (H // (16 * nmt))
    splits = max(1, min(ntiles // 4, sms * (2 if base >= 8 else 1) // base))
    tps = -(-ntiles // splits)
    return 16 * nmt, stages, -(-ntiles // tps)


def attention_schedule(info, chip):
    chip = resolve_chip(chip)
    profile = NvidiaTarget(chip).profile
    heads, stages, splits = select_attention(info.B, info.H, info.S, sms=profile.sms)
    if info.H % heads:
        heads, stages = 16, 3
    if not fits_shared_memory(heads, stages, chip):
        stages = 2
    if tiling_mode() == TilingMode.DEFAULT and chip in ("sm_100", "sm_100a"):
        from ..sm100.attention import tuned_decode

        heads, stages, splits = tuned_decode(info) or (heads, stages, splits)
    return attention_mma(info.dtype, heads=heads, stages=stages, splits=splits)
