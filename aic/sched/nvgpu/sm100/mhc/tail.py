"""Choose the HC tail thread count and dependent launch policy."""

from dataclasses import dataclass


@dataclass(frozen=True)
class HcTailSchedule:
    threads: int
    pdl: bool
    preload: int = 2


def supports_tail_shape(m, h):
    return type(m) is int and type(h) is int and 1 <= m <= 16 and 0 < h <= 8192 and h % 256 == 0


def hc_tail_schedule(hidden, pdl):
    return HcTailSchedule(hidden // 8, pdl)
