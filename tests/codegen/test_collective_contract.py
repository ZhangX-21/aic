"""Logical collective results and target-specific eligibility are independent."""
import pytest

from aic.targets.nvgpu.common import collective
from aic.core.dtypes import bfloat16, int32
from aic.problems.communication.agpush import PushProblem
from aic.problems.communication.oneshot_ar import OneShotProblem
from aic.core.errors import PolyUnsupported
from aic.sched.nvgpu.sm100.communication.agpush import validate_push_world
from aic.core.codegen.nvgpu.sm100.communication.lowering import lower_agpush, lower_oneshot


@pytest.mark.parametrize("broadcast", [False, True])
def test_push_world_is_not_a_semantic_limit(broadcast):
    p = PushProblem(2, 2048 if broadcast else 4096, int32 if broadcast else bfloat16)
    collective.check_push(p, broadcast=broadcast)
    with pytest.raises(ValueError, match="four ranks"):
        validate_push_world(p.world)
    with pytest.raises(ValueError, match="four ranks"):
        lower_agpush(p, counters=4, slot_bytes=8192, broadcast=broadcast)


@pytest.mark.parametrize("rows,width,world", [(1, 4096, 2), (1, 2048, 4), (17, 4096, 4)])
def test_sum_target_limits_do_not_restrict_semantics(rows, width, world):
    p = OneShotProblem(rows, width, world)
    collective.check_oneshot(p)
    with pytest.raises(PolyUnsupported, match="TP4"):
        lower_oneshot(p, 16)


@pytest.mark.parametrize("broadcast,limit", [(True, 2**31), (False, 2**29)])
def test_push_poll_index_limit(broadcast, limit):
    for vectors in (limit - 1, limit):
        p = PushProblem(4, vectors * (4 if broadcast else 8), int32 if broadcast else bfloat16)
        collective.check_push(p, broadcast=broadcast)
        if vectors == limit:
            with pytest.raises(ValueError, match="indices"):
                lower_agpush(p, counters=64, slot_bytes=16 * vectors, broadcast=broadcast)
        else:
            lower_agpush(p, counters=64, slot_bytes=16 * vectors, broadcast=broadcast)


def test_gather_rejects_reordered_source_axes(monkeypatch):
    p = PushProblem(4, 4096, bfloat16)
    program = collective.read_linalg(collective.import_push(p, broadcast=False))
    program.stmts[0].ins[0].dims.reverse()
    monkeypatch.setattr(collective, "read_linalg", lambda text: program)
    with pytest.raises(PolyUnsupported, match="source order"):
        collective.check_push(p, broadcast=False)


def test_broadcast_rejects_wrong_source_rank(monkeypatch):
    p = PushProblem(4, 2048, int32)
    text = collective.import_push(p, broadcast=True)
    changed = text.replace('aic.source = "0"', 'aic.source = "1"')
    assert text != changed
    monkeypatch.setattr(collective, "import_push", lambda *args, **kwargs: changed)
    with pytest.raises(PolyUnsupported, match="source order"):
        collective.check_push(p, broadcast=True)
