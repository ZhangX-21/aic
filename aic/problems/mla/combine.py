"""Local weighted merge of split attention tiles."""
from dataclasses import dataclass


@dataclass(frozen=True)
class MlaCombineProblem:
    batch: int
    tiles: int
    heads: int = 16
    width: int = 512
