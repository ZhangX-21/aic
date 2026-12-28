import pytest

from aic.core.dtypes import bfloat16, int32
from aic.problems.communication.agpush import PushProblem
from aic.core.codegen.nvgpu.sm100.communication.lowering import lower_agpush


@pytest.mark.parametrize("blocks", [1, 64, 128])
def test_shared_plane(blocks):
    p = PushProblem(4, 32768, bfloat16)
    plan = lower_agpush(p, counters=blocks, slot_bytes=65536)
    assert plan.blocks == blocks and plan.threads % 32 == 0
    assert plan.vectors == 4096
    for world, counters, capacity, elements in [
        (4, blocks, 16, 16), (2, blocks, 16, 8), (4, 0, 16, 8),
        (4, blocks, 15, 8), (4, blocks, 16, 7),
    ]:
        with pytest.raises(ValueError):
            lower_agpush(PushProblem(world, elements, bfloat16), counters=counters, slot_bytes=capacity)


def test_single_pass_limits():
    p = PushProblem(4, 16384, bfloat16)
    opts = dict(counters=152, slot_bytes=1 << 20)
    plan = lower_agpush(p, **opts)
    assert plan.pdl and plan.single_pass
    assert not lower_agpush(p, pdl=False, **opts).pdl
    assert not lower_agpush(p, specialize=False, **opts).single_pass
    assert not lower_agpush(p, counters=1, slot_bytes=1 << 20).single_pass


def test_broadcast_uses_one_vector_per_four_indices():
    p = PushProblem(4, 8192, int32)
    opts = dict(counters=64, slot_bytes=65536)
    plan = lower_agpush(p, broadcast=True, **opts)
    assert not plan.pdl and plan.vectors == 2048 and plan.threads == 32
    assert lower_agpush(PushProblem(4, 16384, bfloat16), **opts).threads == 128
    assert not lower_agpush(p, counters=1, slot_bytes=65536, broadcast=True).single_pass
    with pytest.raises(ValueError):
        lower_agpush(PushProblem(4, 16388, int32), broadcast=True, **opts)
    with pytest.raises(ValueError):
        lower_agpush(p, **opts)


@pytest.mark.parametrize("rank", [0, 3])
def test_broadcast_binding(monkeypatch, rank):
    from aic.core.implementations import implementations
    from aic.targets.nvgpu.sm100.mla import push

    monkeypatch.setattr(push, "load_kernels", lambda text: text)
    monkeypatch.setattr(push, "Launcher", lambda *args, **kw: (args, kw))
    opts = dict(backend="nvgpu", route="kernel", exact=True, problem=PushProblem(4, 8192, int32), counters=64, slot_bytes=65536)
    args, kw = implementations.bind("mla_topk_bcast", rank=rank, **opts)
    assert args[1:] == ("mla_topk_bcast", (64, 1, 1), (32, 1, 1), 0, 7)
    assert kw == dict(pdl=False, scalars=(rank, 65536))
    for bad in (-1, 4):
        with pytest.raises(ValueError):
            implementations.bind("mla_topk_bcast", rank=bad, **opts)


@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize("blocks", [1, 152])
def test_peer_handoff(monkeypatch, rank, blocks):
    from aic.core.implementations import implementations
    from aic.targets.nvgpu.sm100.mla import push

    monkeypatch.setattr(push, "load_kernels", lambda text: text)
    monkeypatch.setattr(push, "Launcher", lambda text, *args, **kw: text)
    text = implementations.bind("mla_ag_push", backend="nvgpu", route="kernel", exact=True,
                                problem=PushProblem(4, 16384, bfloat16), counters=blocks, slot_bytes=65536, rank=rank,
                                pdl=True, specialize=True)
    assert "multimem" not in text
    send, poll = text.split("griddepcontrol launch_dependents")
    assert send.count("st.relaxed.sys") == 3
    assert poll.count("ld.relaxed.sys") == poll.count("st.relaxed.sys") == 1
    assert poll.index("ld.relaxed.sys") < poll.index("st.relaxed.sys")
    if blocks == 152:
        assert send.index("griddepcontrol wait") < send.index("ld.global.v4") < send.index("st.relaxed.sys")
