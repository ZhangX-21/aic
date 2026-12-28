"""Bind the split-KV kernel pair lazily and allocate independent scratch per call."""

from threading import Lock

import torch

from aic.core.dtypes import bfloat16

from aic.targets.nvgpu.common.memory import dense_input
from aic.targets.nvgpu.runtime import Launcher, PtxModule


class AttentionRuntime:
    def __init__(self, plan, main, combine):
        self.plan = plan
        self.main = main
        self.combine = combine
        self.devices = {}
        self._bind_lock = Lock()

    def __call__(self, *inputs):
        p = self.plan.problem
        if len(inputs) != 2:
            raise ValueError("decode expects Q and KV")
        q, kv = inputs[p.q], inputs[p.kv]
        dtype = torch.bfloat16 if p.dtype == bfloat16 else torch.float16
        if (any(not isinstance(t, torch.Tensor) or not t.is_cuda or t.layout != torch.strided
                or t.dtype != dtype for t in inputs)
                or q.device != kv.device or q.shape != (p.B, p.H, 576) or kv.shape != (p.B, p.S, 576)):
            raise ValueError("Q and KV must match the compiled decode and share a CUDA device")
        with torch.cuda.device(q.device):
            pair = self.devices.get(q.device)
            if pair is None:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("warm up attention on this device before CUDA graph capture")
                with self._bind_lock:
                    pair = self.devices.get(q.device)
                    if pair is None:
                        pair = _bind(self.main, "mla_main", 4), _bind(self.combine, "mla_combine", 3)
                        self.devices[q.device] = pair
            main, combine = pair
            partials, stats = allocate_workspace(q, self.plan)
            out = q.new_empty((p.B, p.H, 512))
            main([dense_input(q), dense_input(kv), partials, stats])
            combine([partials, stats, out])
            return [out]


def allocate_workspace(q, plan):
    """Both contiguous regions are aligned because each partial row spans 512 floats."""
    sizes = plan.workspace_elements
    return q.new_empty((sum(sizes),), dtype=torch.float32).split(sizes)


def _bind(kernel, name, count):
    ptx, smem, block, grid = kernel
    return Launcher(PtxModule(ptx), name, grid, block, smem, count)
