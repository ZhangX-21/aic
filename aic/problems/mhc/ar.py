"""Fixed four-stream residual update and optional tensor-parallel reduction."""
from dataclasses import dataclass

HC = 4
HIDDEN = 4096
MIX = HC * (HC + 2)


@dataclass(frozen=True)
class MhcProblem:
    tokens: int
    world: int
    comb_logits: bool
    return_logits: bool
