"""Peer agreement is an eager contract, before the epoch writes."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from aic.core.dtypes import int32
from aic.problems.communication.agpush import PushProblem
from aic.module.communication import agpush
from aic.core.errors import PolyUnsupported


@pytest.mark.parametrize("failed", range(4))
def test_rank_declines(monkeypatch, failed):
    ws = SimpleNamespace(counter=torch.zeros(4), world_size=4, group=None, push_id=17, max_push_size=8192)
    launch = Mock()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(agpush.implementations, "bind", lambda *a, rank, **kw: None if rank == failed else launch)

    def exchange(out, local, group):
        peers = out.view(4, -1)
        peers.copy_(local)
        peers[:, 0] = 1
        peers[failed, 0] = 0

    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", exchange)
    for ws.rank in range(4):
        with pytest.raises(PolyUnsupported):
            agpush.bind_push(ws, PushProblem(4, 2048, int32), "mla_topk_bcast", cache={}, width=2048)
    launch.assert_not_called()
    assert not ws.counter.any()


def test_failed_transport_never_publishes(monkeypatch):
    ws = SimpleNamespace(counter=torch.zeros(4), world_size=4, group=None, push_id=17, max_push_size=8192)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    exchange = Mock(side_effect=RuntimeError("process group failed"))
    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", exchange)
    cache = {}
    launch = Mock()
    with pytest.raises(RuntimeError, match="process group failed"):
        agpush.agree_push(ws, cache, 1, (1, 512, 256, 1, 1), lambda: launch)
    exchange.assert_called_once()
    launch.assert_not_called()
    assert not cache


def test_capture_requires_warmup_without_exchange(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    exchange = Mock()
    prepare = Mock()
    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", exchange)
    with pytest.raises(RuntimeError, match="warm up"):
        agpush.agree_push(None, {}, 1, (), prepare)
    launch = Mock()
    assert agpush.agree_push(None, {1: launch}, 1, (), prepare) is launch
    prepare.assert_not_called()
    exchange.assert_not_called()


def test_host_vote_timeout_aborts_late_peers():
    import mmap
    from aic.module.communication.push_vote import HostVote

    with mmap.mmap(-1, 4096) as page:
        try:
            votes = [HostVote(page, rank, 0) for rank in range(4)]
        except OSError:
            pytest.skip("libatomic unavailable")
        with pytest.raises(RuntimeError, match="timed out"):
            votes[0].agree((1,) * 9)
        for vote in votes[1:]:
            with pytest.raises(RuntimeError, match="aborted"):
                vote.agree((1,) * 9)


def test_host_vote_last_arrival_wins_timeout_race(monkeypatch):
    import mmap
    from concurrent.futures import ThreadPoolExecutor
    from aic.module.communication.push_vote import HostVote

    with mmap.mmap(-1, 4096) as page:
        try:
            votes = [HostVote(page, rank, 5) for rank in range(4)]
        except OSError:
            pytest.skip("libatomic unavailable")
        signature = (1,) * 9
        votes[0].timeout = 0
        cas = votes[0].cas

        def before_abort(*args):
            # Pause rank zero after its deadline check. The last arrival
            # completes round one, then a fast peer times out in round two.
            with ThreadPoolExecutor(3) as pool:
                assert all(pool.map(lambda peer: peer.agree(signature), votes[1:]))
            votes[1].timeout = 0
            with pytest.raises(RuntimeError, match="timed out"):
                votes[1].agree(signature)
            return cas(*args)

        # Use the real atomic operation for publication and delay only abort.
        monkeypatch.setattr(votes[0], "cas", lambda *args: cas(*args) if args[2] == 1 else before_abort(*args))
        assert votes[0].agree(signature)
        with pytest.raises(RuntimeError, match="aborted"):
            votes[0].agree(signature)


def test_push_binding_cache_tracks_workspace_and_policy(monkeypatch):
    ws = SimpleNamespace(counter=torch.zeros(4), world_size=4, rank=0, push_id=17,
                         max_push_size=8192, push_vote=SimpleNamespace(agree=lambda fields: True))
    cache = {}
    build = Mock(side_effect=lambda *a, **kw: object())
    monkeypatch.setattr(agpush.implementations, "bind", build)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def bind():
        return agpush.bind_push(ws, PushProblem(4, 2048, int32), "mla_topk_bcast",
                                cache=cache, width=2048)

    first = bind()
    assert bind() is first
    ws.max_push_size *= 2
    larger = bind()
    ws.rank = 1
    other_rank = bind()
    ws.counter = torch.zeros(8)
    more_blocks = bind()
    assert len({first, larger, other_rank, more_blocks}) == build.call_count == 4
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert bind() is more_blocks
    ws.rank = 2
    with pytest.raises(RuntimeError, match="warm up"):
        bind()
    assert build.call_count == 4


def test_gather_cache_separates_launch_options(monkeypatch):
    ws = SimpleNamespace(counter=torch.zeros(4), world_size=4, rank=0, push_id=17,
                         max_push_size=8192, push_vote=SimpleNamespace(agree=lambda fields: True),
                         workspaces=[None] * 4)
    monkeypatch.setattr(agpush, "_validate", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    build = Mock(return_value=Mock())
    monkeypatch.setattr(agpush.implementations, "bind", build)
    gather = agpush.AllGatherPush(ws)
    x, y = torch.empty(1, 128), torch.empty(4, 128)
    gather(x, y)
    gather(x, y)
    gather.pdl = False
    gather(x, y)
    gather.specialize = False
    gather(x, y)
    ws.max_push_size *= 2
    gather(x, y)
    assert build.call_count == 4
