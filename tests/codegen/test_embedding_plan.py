"""Test embedding access legality independently of GPU execution."""

import pytest

from aic.core.codegen.nvgpu.generic.embedding_lowering import lookup_width, lower_embedding
from aic.core.dtypes import bfloat16, int64
from aic.problems.embedding import EmbeddingProblem
from aic.core.codegen.nvgpu.generic.operands import EmbeddingMatch
from aic.core.linalg import Array
from aic.core.errors import PolyUnsupported
from aic.sched.nvgpu.common.embedding import EmbeddingSchedule, embedding_schedule


def _lookup(tokens, columns, copies=0):
    shape = [tokens, copies, columns] if copies else [tokens, columns]
    return EmbeddingMatch(
        EmbeddingProblem(16, tokens, columns, copies, int64, bfloat16),
        (
            Array("ids", [tokens], dtype=int64),
            Array("table", [16, columns], dtype=bfloat16),
            Array("out", shape, dtype=bfloat16),
        ),
    )


@pytest.mark.parametrize("tokens,rows", [(1, 1), (512, 1), (513, 4)])
@pytest.mark.parametrize(
    "columns,width,unroll",
    [(1, 1, 0), (258, 2, 0), (260, 4, 0), (264, 8, 0), (4096, 8, 16), (8448, 8, 0)],
)
def test_lookup_plan(monkeypatch, tokens, rows, columns, width, unroll):
    monkeypatch.setenv("AIC_VEC", "1")
    match = _lookup(tokens, columns)
    schedule = embedding_schedule(match.problem, lookup_width(match))
    plan = lower_embedding(match, schedule)
    assert schedule.width == width
    assert plan.chunks * width == columns
    assert plan.unroll == unroll
    assert plan.block == (32 * rows, 1, 1)
    assert plan.grid == ((tokens + rows - 1) // rows, 1, 1)


def test_embedding_alignment(monkeypatch):
    monkeypatch.setenv("AIC_VEC", "1")
    match = _lookup(7, 256)
    match.arrays[1].align = 4
    assert lookup_width(match) == 2
    with pytest.raises(PolyUnsupported):
        lower_embedding(match, EmbeddingSchedule(1, 8))
    match.arrays[1].strides = [512, 2]
    assert lookup_width(match) == 1
    with pytest.raises(PolyUnsupported):
        lower_embedding(match, EmbeddingSchedule(33, 1))


@pytest.mark.parametrize("tokens,columns", [(1, 4096), (7, 2048)])
def test_mhc_expand_schedule(tokens, columns, monkeypatch):
    monkeypatch.setenv("AIC_VEC", "1")
    match = _lookup(tokens, columns, 4)
    problem = match.problem
    schedule = embedding_schedule(problem, lookup_width(match), "sm_100a")
    plan = lower_embedding(match, schedule)
    assert plan.grid == (tokens, 1, 1)
    assert plan.block == (128, 1, 1)
    assert plan.unroll * plan.lanes * schedule.width == columns
    with pytest.raises(PolyUnsupported, match="SM100"):
        embedding_schedule(problem, 8, "sm_80")
    assert embedding_schedule(problem, 4, "sm_100a").warps_per_row == 1
    for copies in (0, 2):
        other = _lookup(tokens, columns, copies)
        assert embedding_schedule(other.problem, 8, "sm_100a").warps_per_row == 1


@pytest.mark.parametrize("warps", [0, 33])
def test_invalid_embedding_warps(warps):
    with pytest.raises(PolyUnsupported, match="launch"):
        lower_embedding(_lookup(7, 2048, 4), EmbeddingSchedule(1, 8, warps))


def test_lookup_policy_is_frozen_at_selection(monkeypatch):
    match = _lookup(7, 2048, copies=4)
    monkeypatch.setenv("AIC_VEC", "1")
    schedule = embedding_schedule(match.problem, lookup_width(match), "sm_100a")
    monkeypatch.setenv("AIC_VEC", "0")
    assert lower_embedding(match, schedule).schedule.width == 8
    assert embedding_schedule(match.problem, lookup_width(match), "sm_100a").width == 1
