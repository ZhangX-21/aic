"""Balance concurrent lookups and column parallelism for fused expansion."""

from dataclasses import dataclass

from aic.problems.embedding import EmbeddingProblem
from aic.sched.nvgpu.target import NvidiaTarget, resolve_chip
from aic.sched.strategy import vectorization_enabled


@dataclass(frozen=True)
class EmbeddingSchedule:
    rows_per_block: int
    width: int
    warps_per_row: int = 1


def embedding_schedule(
    problem: EmbeddingProblem, max_width: int, chip: str | None = None
) -> EmbeddingSchedule:
    if not vectorization_enabled():
        max_width = 1
    if NvidiaTarget(resolve_chip(chip)).is_sm100:
        from ..sm100.rows import split_embedding

        if split_embedding(problem, max_width):
            return EmbeddingSchedule(1, 8, warps_per_row=4)
    return EmbeddingSchedule(1 if problem.tokens <= 512 else 4, min(8, max_width))
