"""In-place MLA index broadcast on the same stream and workspace as head gather."""
import torch

from aic.module.communication.agpush import bind_push
from aic.core.dtypes import int32
from aic.problems.communication.agpush import PushProblem


class TopkBroadcast:
    def __init__(self, workspace):
        self.workspace = workspace
        self.cache = {}

    def __call__(self, x):
        ws = self.workspace
        rows = x.size(0) if x.ndim else 0
        problem = PushProblem(ws.world_size, x.numel(), int32)
        launch = bind_push(ws, problem, "mla_topk_bcast", cache=self.cache, width=2048,
                           operands=((x, (rows, 2048), torch.int32),))
        launch([x, *ws.workspaces, ws.workspaces[ws.rank], ws.counter])
        return x
