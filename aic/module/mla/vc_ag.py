"""Fused BF16 value projection and four-rank head gather."""
import torch

from aic.module.communication.agpush import agree_push

from aic.core.implementations import implementations
from aic.targets.nvgpu.sm100.mla import vc_binding  # noqa: F401
from aic.problems.mla.bmm import MlaBmmProblem


class VcAg:
    """Use identical shapes, tile size and collective order on the workspace stream."""

    def __init__(self, workspace, nc=32):
        self.workspace = workspace
        self.nc = nc
        self.cache = {}

    def __call__(self, attn, weight, out):
        ws = self.workspace
        t = attn.size(0) if attn.ndim else 0
        key = t, ws.world_size, ws.counter.numel(), ws.max_push_size, self.nc, ws.rank
        operands = ((attn, (t, 16, 512), torch.bfloat16), (weight, (16, 512, 256), torch.bfloat16),
                    (out, (64, t, 256), torch.bfloat16))

        def prepare():
            from aic.targets.nvgpu.linalg import read_linalg
            from aic.importer.mla.bmm import import_projection

            local = MlaBmmProblem(t, 16, 512, 256, 512)
            source = import_projection(local, (t * 256, 256, 1))
            program = read_linalg(source, fuse_special=True, chip="sm_100a")
            launch = implementations.bind("mla_vc_ag", backend="nvgpu", route="kernel", exact=True,
                                          program=program, world=ws.world_size, rank=ws.rank,
                                          blocks=ws.counter.numel(), slot_bytes=ws.max_push_size, nc=self.nc)
            return launch

        launch = agree_push(ws, self.cache, key, (2, t, 256, self.nc, 0), prepare, operands)
        launch([attn, weight, out, *ws.workspaces, ws.workspaces[ws.rank], ws.counter])
