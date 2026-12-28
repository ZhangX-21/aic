"""TP4 HCA combine with dedicated two-phase peer push buffers."""

import os

import torch
import torch.distributed as dist
from .push_vote import group_vote
from .multicast import MulticastWorkspace
from aic.core.codegen.nvgpu.sm100.communication.lowering import MulticastLayout
from aic.core.implementations import implementations
from aic.targets.nvgpu.linalg import read_linalg
from aic.targets.nvgpu.sm100.hca import combine_binding  # noqa: F401
from aic.importer.attention import import_combine
from aic.module.runtime import ColdCapture


class CombineWorkspace:
    """Collectively allocate independent push slots on all four ranks."""

    def __init__(self, group, slot_bytes, blocks):
        sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        if not 0 < blocks <= sms or slot_bytes <= 0 or slot_bytes % 16:
            raise ValueError("invalid push geometry")
        self.world_size = 4
        self.group = group
        self.rank = dist.get_rank(group)
        self.max_push_size = slot_bytes
        self.owner = MulticastWorkspace(group, MulticastLayout(self.world_size, 1, slot_bytes // 2))
        self.counter = torch.zeros(blocks, dtype=torch.int32, device=self.owner.buffer.device)
        # A live allocation on group rank zero identifies this plane on all peers.
        token = torch.tensor(self.counter.data_ptr(), device=self.counter.device)
        dist.broadcast(token, src=dist.get_global_rank(group, 0), group=group)
        self.push_id = token.item()
        self.push_vote = group_vote(group, self.counter.device)
        self.workspaces = [self.owner.handle.get_buffer(i, [8, slot_bytes], torch.uint8) for i in range(4)]
        # The symmetric plane and counter have fixed storage for this workspace.
        self.reserved = tuple((v.data_ptr(), v.data_ptr() + v.nbytes) for v in (*self.workspaces, self.counter))


class CombinePush:
    """The aic combine_push: k = CombinePush(comm, nt, tpr, ratio); out = k(partial, maximum, sums, sink, late_sync) (same contract as sglang's swapab_combine_push)."""

    def __init__(self, comm, nt, tokens_per_req, compress_ratio, *, specialize=True):
        self.specialize = specialize

        self.comm = comm
        self.nt = nt
        self.tpr = tokens_per_req
        self.ratio = compress_ratio
        self.nprog = comm.counter.view(torch.int32).numel()
        self.cache = {}

    def _launcher(self, bs):
        if bs not in self.cache:
            if torch.cuda.is_current_stream_capturing():
                raise ColdCapture("warm up combine before graph capture")
            regions = os.getenv("AIC_COMPUTE_REGIONS") == "1"
            source = import_combine(bs, self.nt, regions=regions)
            launch = implementations.bind(
                "hca_combine", backend="nvgpu", route="kernel", exact=True, program=read_linalg(source),
                ranks=self.comm.world_size, tpr=self.tpr, ratio=self.ratio, rank=self.comm.rank,
                blocks=self.nprog, slot_bytes=self.comm.max_push_size, specialize=self.specialize,
            )
            if launch is None:
                raise ValueError("unsupported combine configuration")
            self.cache[bs] = launch
        return self.cache[bs]

    def __call__(self, partial, maximum, sums, sink, late_sync):
        comm = self.comm
        if partial.ndim != 4:
            raise ValueError("expected four-dimensional partials")
        bs = partial.shape[0]
        if torch.cuda.current_stream() != comm.owner.stream:
            raise ValueError("combine must run on its workspace stream")
        sync, el, pos, tpr, ratio = late_sync
        if (tpr, ratio) != (self.tpr, self.ratio) or not 1 <= bs <= 16:
            raise ValueError("unexpected token layout")
        stats = (bs, self.nt, 16)
        specs = ((partial, (*stats, 512), torch.float32),
                 (maximum, stats, torch.float32), (sums, stats, torch.float32),
                 (sink, (16,), torch.float32), (el, (bs,), torch.int32),
                 (pos, (bs,), torch.int64), (sync, (sync.numel(),), torch.int32))
        if sync.numel() < 8 + bs or sync.data_ptr() % 8:
            raise ValueError("invalid late synchronization buffer")
        reserved = [(x.data_ptr(), x.data_ptr() + x.nbytes) for x in (*comm.workspaces, comm.counter)]
        for tensor, shape, dtype in reversed(specs):
            if (tensor.device != comm.counter.device or tensor.dtype != dtype
                    or tensor.shape != shape or not tensor.is_contiguous()
                    or tensor.is_neg() or tensor.data_ptr() % tensor.element_size()
                    or (tensor is partial and tensor.data_ptr() % 16)):
                raise ValueError("invalid combine input")
            start = tensor.data_ptr()
            end = start + tensor.nbytes
            if any(start < high and low < end for low, high in reserved):
                raise ValueError("input overlaps a writable buffer")
            if tensor is sync:
                reserved.append((start, end))
        out = torch.empty(bs, comm.world_size * 16, 512, dtype=torch.bfloat16, device=partial.device)
        ws = list(comm.workspaces)
        self._launcher(bs)([partial, maximum, sums, sink, out, *ws, ws[comm.rank], comm.counter.view(torch.int32), sync, el, pos])
        return out
