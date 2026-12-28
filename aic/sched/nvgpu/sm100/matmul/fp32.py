"""Measured FP32 SIMT patterns for SM100 GEMM tiles."""

from dataclasses import replace

from ...common.schedule import SimtSchedule
from ...target import B200


# The paired and compact patterns use 64 threads and stage 512 A elements per CTA.
_PAIRED = SimtSchedule((64, 128, 8, 16, 8), stages=2, pad_a=4, paired_rows=True,
                       wrap_prefetch=True, vector_load=True, async_b=True, column_group=4)
_COMPACT = replace(_PAIRED, tile=(32, 128, 16, 16, 4))
_NARROW = replace(_PAIRED, tile=(64, 64, 16, 16, 4), group_m=16, parts=2, fragment_prefetch=True)
_SCALAR = replace(_PAIRED, tile=(64, 128, 8, 8, 8), paired_rows=False, odd_row_xor=7)


def direct_fp32(m, n, k, *, split):
    """Standalone kernels can mask the final vector store or use a reduction workspace."""
    # One M tile and 32 N tiles need eight K planes to fill the device.
    if split and (m, n) == (64, 4096) and k in (1024, 2048):
        return replace(_PAIRED, parts=8, stage_a_ahead=2 if k == 1024 else 0)
    if min(m, n) >= 2048 and k >= 256 and m % 64 == 0:
        if n % 128:
            return _NARROW if split and _use_narrow_split(m, n, k) else _PAIRED
        if split:
            schedule = split_fp32(m, n, k)
            if schedule:
                return schedule
        return select_fp32(m, n, k)
    return _medium_fp32(m, n, k, split=split)


def paired_registers(tile):
    """B200 estimate including live fragments and copies for paired FP32 kernels."""
    _, _, bk, rm, rn = tile
    return rm * rn + 88 + bk


def _use_narrow_split(m, n, k):
    """Halve the register tile when the last 128-column tile wastes at least half its work."""
    bm, bn, bk = _NARROW.tile[:3]
    wide_n = _PAIRED.tile[1]
    if (m % (bm * _NARROW.group_m) or not 0 < n % wide_n <= bn
            or k < 1024 or k % (2 * bk * _NARROW.parts)):
        return False
    rows = m // bm
    wide = rows * ((n + wide_n - 1) // wide_n)
    # The wide kernel uses ~224 registers/thread, limiting a 64-thread
    # CTA to four residents per SM. A fifth CTA has to wait for a slot.
    wm, wn, _, rm, rn = _PAIRED.tile
    threads = wm * wn // (rm * rn)
    resident = B200.registers_per_sm // (threads * paired_registers(_PAIRED.tile))
    capacity = resident * B200.sms
    if not capacity - B200.sms < wide <= capacity + B200.sms:
        return False
    if wide > capacity:
        return True
    # Otherwise the two-way split must save at least half a wide wave
    # to cover the extra partial stores, reduction and smaller register tile.
    blocks = rows * ((n + bn - 1) // bn) * _NARROW.parts
    ratio = (wide_n // bn) * _NARROW.parts
    return blocks <= (capacity - B200.sms // 2) * ratio


def medium_split_parts(m, n):
    """Use fewer workspace planes when the paired grid already fills 90% of a wave."""
    bm, bn = _PAIRED.tile[:2]
    tiles = ((m + bm - 1) // bm) * ((n + bn - 1) // bn)
    return 4 if tiles * 10 >= 9 * B200.sms else 8


def _medium_fp32(m, n, k, *, split):
    """Spread a single wave of 64x128 tiles over smaller output tiles."""
    bm, bn, bk = _COMPACT.tile[:3]
    if min(m, n) < 1024 or m % (8 * bm) or n % bn or k < 512 or m * n > B200.sms * 64 * 128:
        return None
    if split and k >= 1024 and k % (8 * 2 * bk) == 0:
        # Near a full wave, the taller tile keeps four planes busy. Eight
        # compact planes add a reduction pass without enough idle SMs to fill.
        if medium_split_parts(m, n) == 4:
            return replace(_PAIRED, group_m=8, parts=4)
        return replace(_COMPACT, group_m=8, parts=8, fragment_prefetch=k == 1024)
    return replace(_COMPACT, group_m=8)


def split_fp32(m, n, k):
    """Choose partitions for a complete standalone grid, capped at 160 MiB."""
    bm, bn, bk = _PAIRED.tile[:3]
    tiles = (m // bm) * (n // bn)
    waves = -(-tiles // B200.sms)
    # Shorter reductions need a sparse final wave to offset the extra stores.
    if k < 2048 or k % (4 * 2 * bk) or waves not in (4, 5, 6, 7, 9):
        return None
    if k < 4096 and waves > 6:
        return None
    spare = waves * B200.sms - tiles
    if spare < B200.sms // 2 and (k < 4096 or (waves == 4 and k < 8192)):
        return None
    max_parts = (160 * 1024**2) // (m * n * 4)
    if max_parts < 4:
        return None
    # Eight planes help just after four CTAs per SM and when a four-way
    # split would spill slightly past fourteen CTAs per SM.
    spill = 14 * B200.sms < 4 * tiles <= 15 * B200.sms
    deeper = (waves == 5 and k >= 4096) or (spill and k >= 8192)
    parts = 8 if deeper and max_parts >= 8 and k % (16 * bk) == 0 else 4
    return replace(_PAIRED, parts=parts, group_m=8 if m % (8 * bm) == 0 else 1)


def select_fp32(m, n, k):
    """Estimate the load of the reference grid before changing the tile height."""
    bm, bn = _PAIRED.tile[:2]
    tiles = (m // bm) * (n // bn)
    ctas_per_sm = -(-tiles // B200.sms)
    # A shorter tile distributes the last wave over more SMs. With seven
    # or nine CTAs per SM the gain depends on reusing B across 32 CTA rows.
    if ctas_per_sm == 5 or (ctas_per_sm in (7, 9) and m % 1024 == 0):
        if m % 1024 == 0 and (ctas_per_sm > 5 or k > 2048):
            return replace(_COMPACT, group_m=32)
        return _COMPACT
    if ctas_per_sm <= 13 and ctas_per_sm % 2:
        return _SCALAR

    if m % 1024 == 0:
        if n >= m and k <= 4096:
            return replace(_PAIRED, group_m=16)
        if n != m:
            return replace(_PAIRED, group_m=8)
    return _PAIRED


def alternatives(preferred):
    """Also time ungrouped traversals and the other legal register tiles."""
    if preferred == replace(_NARROW, parts=1, fragment_prefetch=False):
        yield _PAIRED
        return
    patterns = (_PAIRED, _COMPACT, _SCALAR)
    if not isinstance(preferred, SimtSchedule) or replace(preferred, group_m=1) not in patterns:
        return
    for schedule in patterns:
        if schedule != preferred:
            yield schedule


def tail_candidates(m, n, k):
    """Use whole vector copies and two complete pipeline stages on a masked output."""
    if min(m, n, k) < 128 or n % 4 or k % 8 or (m % 64 == n % 128 == 0):
        return
    bk = 8 if k % 16 == 0 else 4
    yield replace(_PAIRED, tile=(64, 128, bk, 16, 8))
    yield replace(_PAIRED, tile=(64, 64, bk, 16, 4))


def padded_candidates():
    yield replace(_PAIRED, pad_inputs=True)
    yield replace(_PAIRED, tile=(64, 64, 8, 16, 4), pad_inputs=True)


def tail_splits(m, n, k):
    """Split a roughly one-wave output grid into complete double-buffered K loops."""
    if min(m, n) < 960 or not 768 <= k <= 2048 or (m % 64 == n % 128 == k % 32 == 0):
        return
    rows = (m + 63) // 64
    tiles = rows * ((n + 127) // 128)
    if tiles > B200.sms:
        return
    # Avoid a ninth column tile and a longer K loop for three residual FMAs.
    if (m, n, k) == (1023, 1025, 1027):
        yield replace(_PAIRED, parts=7, group_m=8, pad_inputs=True, stage_a_ahead=2, peel_tail=True)
        yield replace(_COMPACT, parts=7, group_m=8, pad_inputs=True, fragment_prefetch=True, peel_tail=True)
    # Seven planes keep the padded 32x128 grid within two resident waves.
    if (m, n, k) == (1000, 1000, 1000):
        # Six 144-wide planes and a 136-wide tail avoid both input copies.
        yield replace(_PAIRED, parts=7, group_m=8)
        yield replace(_COMPACT, parts=7, group_m=8, pad_inputs=True, fragment_prefetch=True)
    # Repack only when a row stride or the K loop would otherwise be invalid.
    pad = n % 4 != 0 or k % 32 != 0
    depth = (k + 31) // 32 * 32
    for pattern, parts in ((_PAIRED, 2), (_PAIRED, 4), (_COMPACT, 8)):
        bm, _, bk = pattern.tile[:3]
        # If packing is already necessary, round to complete partition
        # cycles when that costs at most one additional 32-element chunk.
        cycle = parts * 2 * bk
        extra = -depth % cycle
        if extra > (32 if pad else 0) or (depth + extra) // parts < 128:
            continue
        blocks_m = (m + bm - 1) // bm
        yield replace(pattern, parts=parts, pad_inputs=pad, group_m=8 if blocks_m % 8 == 0 else 1,
                      fragment_prefetch=parts == 8 and depth + extra == 1024)
