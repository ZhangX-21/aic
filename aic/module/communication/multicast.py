"""Symmetric buffer lifetime shared by the two TP4 communication paths."""

import torch


class MulticastWorkspace:
    """Each protocol owns a separate buffer and completion count."""

    def __init__(self, group, layout):
        import torch.distributed as dist
        import torch.distributed._symmetric_memory as symmetric

        if dist.get_world_size(group) != layout.world or dist.get_backend(group) != "nccl":
            raise ValueError("Multicast requires a TP4 NCCL group")
        self.stream = torch.cuda.current_stream()
        device = self.stream.device
        properties = torch.cuda.get_device_properties(device)
        if torch.cuda.get_device_capability(device) != (10, 0) or properties.multi_processor_count < 128:
            raise ValueError("Multicast requires at least 128 SMs on SM100")
        rank = dist.get_rank(group)
        with torch.inference_mode(False):
            self.buffer = symmetric.empty(*layout.buffer_shape, dtype=torch.bfloat16, device=device)
            self.counter = torch.zeros(1, dtype=torch.int64, device=device)
        self.handle = symmetric.rendezvous(self.buffer, group)
        if self.handle is None or not self.handle.multicast_ptr:
            raise RuntimeError("Collective requires NVLink multicast")
        self.buffer.zero_()
        self.stream.synchronize()
        self.handle.barrier()
        self.local = self.buffer.data_ptr()
        displacement = self.local - int(self.handle.buffer_ptrs[rank])
        offset = displacement + layout.rank_offset(rank)
        self.multicast = int(self.handle.multicast_ptr) + offset
        self.peers = tuple(int(base) + displacement for base in self.handle.buffer_ptrs)
        self.targets = tuple(base + layout.rank_offset(rank) for base in self.peers)
