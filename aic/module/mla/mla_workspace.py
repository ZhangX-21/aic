"""Stream-local resources for the MLA collectives."""
from weakref import ref

import torch


def push_key(stream, comm, group):
    return stream, ("push", id(comm), group, comm.max_push_size, comm.config.num_push_blocks)


def push_workspace(cache, comm, group, route, rows, width):
    """Agree on the model branch and workspace before lazy collective allocation.

    TP participants must enter the same opt-in sites on the same group.
    Captures require a completed eager warmup on the capturing stream.
    """
    from aic.module.communication.combine import CombineWorkspace

    stream = torch.cuda.current_stream()
    key = push_key(stream, comm, group)
    ws = cache.get(key)
    # A shared workspace can serve multiple shapes. Only replay a branch
    # agreed by all ranks for this stream and workspace generation.
    warm = key, route, rows, width
    if torch.cuda.is_current_stream_capturing():
        if warm not in cache or (route and (ws is None or cache[warm]() is not ws)):
            raise RuntimeError("warm up the MLA push workspace before capture")
        return ws
    signature = torch.tensor([route, rows, width, comm.max_push_size, comm.config.num_push_blocks,
                              ws.push_id if ws is not None else 0], device=stream.device)
    peers = signature.new_empty(4 * signature.numel())
    torch.distributed.all_gather_into_tensor(peers, signature, group=group)
    if not torch.equal(peers.view(4, -1), signature.expand(4, -1)):
        raise RuntimeError("inconsistent MLA push branch or workspace warmup")
    if route and ws is None:
        ws = CombineWorkspace(group, comm.max_push_size, comm.config.num_push_blocks)
        cache[key] = ws
    # The allocator can reuse push_id after release. Do not pin an old plane.
    cache[warm] = ref(ws) if route else None
    return ws
