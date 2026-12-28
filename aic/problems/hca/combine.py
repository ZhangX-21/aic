from dataclasses import dataclass

@dataclass(frozen=True)
class HcaCombineProblem:
    tokens: int
    tiles: int
    ranks: int
    tokens_per_request: int
    ratio: int
