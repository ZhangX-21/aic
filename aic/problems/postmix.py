"""Cross-head BF16 contraction and per-128 E4M3 quantization."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PostmixProblem:
    tokens: int
    groups: int
    columns: int
    heads: int
    position_type: str | None = None

    @property
    def head_dim(self):
        return self.groups * self.columns // self.heads
