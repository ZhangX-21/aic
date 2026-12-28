"""In-place 64-wide GPT-J rotation over two strided sets of heads."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Rope64Problem:
    M: int
    QH: int
    KH: int
    QS: int
    QHS: int
    KS: int
    KHS: int
