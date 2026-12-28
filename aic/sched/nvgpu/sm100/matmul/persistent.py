"""Persistent CTA-pair scheduling shared by TF32 and FP8 GEMM."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PersistentWaves:
    pairs: int
    full_waves: int
    tail_pairs: int
    split: bool


def plan_waves(tiles, pairs, bn=256, *, multicast=False):
    """Split each remaining 256-column tile across two pairs if they fit in one wave."""
    if tiles <= 0 or pairs <= 0:
        raise ValueError("persistent GEMM requires positive tile and pair counts")
    full, tail = divmod(tiles, pairs)
    # Multicast partners must traverse the same N columns in lockstep.
    split = not multicast and bn == 256 and 0 < 2 * tail <= pairs
    tail_pairs = 2 * tail if split else tail
    return PersistentWaves(pairs if full else tail_pairs, full, tail_pairs, split)


def balanced_count(total, capacity):
    """Smallest number of persistent workers that preserves the minimum wave count."""
    if total <= 0 or capacity <= 0:
        raise ValueError("persistent GEMM requires positive tile and worker counts")
    waves = -(-total // capacity)
    return -(-total // waves)


def pair_count(total, max_pairs, bn=256, *, prefer_split=False):
    """Choose the balanced grid unless a split tail can save a half wave."""
    pairs = balanced_count(total, max_pairs)
    if bn == 256 and 2 * total <= max_pairs:
        return max_pairs
    if prefer_split and total % pairs and plan_waves(total, max_pairs, bn).split:
        return max_pairs
    return pairs
