"""Ordered array bindings shared by whole-graph matching and kernel lowering."""

from dataclasses import dataclass

from aic.core.linalg import Array
from aic.problems.embedding import EmbeddingProblem
from aic.problems.group_quant import GroupQuantProblem
from aic.problems.rope import RopeProblem


@dataclass(frozen=True)
class GroupQuantMatch:
    problem: GroupQuantProblem
    source: Array
    codes: Array
    scales: Array


@dataclass(frozen=True)
class RopeMatch:
    problem: RopeProblem
    source: Array
    frequencies: Array
    positions: Array
    output: Array


@dataclass(frozen=True)
class EmbeddingMatch:
    problem: EmbeddingProblem
    arrays: tuple[Array, Array, Array]
