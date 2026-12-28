"""Interleaved BF16 rotation over 32 complex pairs per head."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RopeProblem:
    tokens: int
    heads: int
    position_type: str
    inverse: bool
    norm_eps: float | None = None

    @property
    def columns(self):
        return 512 if self.norm_eps is not None else 64

    @property
    def rows(self):
        return self.tokens * self.heads
