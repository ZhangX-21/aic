"""BF16 KV latent rows, each with 512 columns."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Rms512Problem:
    rows: int
    stride: int
    eps: float
