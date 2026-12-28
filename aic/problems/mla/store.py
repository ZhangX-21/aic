"""FP32 scales, 512 E4M3 values and 64 BF16 rotary values per token."""
from dataclasses import dataclass


@dataclass(frozen=True)
class StoreProblem:
    tokens: int
    rope_stride: int
    cache_stride: int
    loc64: bool
