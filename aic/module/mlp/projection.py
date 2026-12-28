import torch

from aic.targets.nvgpu.common.contracts import projection_problem
from aic.core.codegen.nvgpu.sm100.projection.lowering import DOWN_LAYOUT
from aic.problems.mlp.projection import DownProblem, GateUpProblem
from aic.module.communication.multicast import MulticastWorkspace
from aic.module.projection import _Projection
from aic.core.errors import PolyUnsupported
from aic.sched.nvgpu.sm100.projection.schedule import supports_projection_rows


class GateUp(_Projection):
    def __init__(self, rows, quant_in=True):
        if type(quant_in) is not bool or not supports_projection_rows(rows):
            raise PolyUnsupported("invalid GateUp configuration")
        role = "gate_up_bf16" if quant_in else "gate_up_fp8"
        super().__init__(projection_problem(role, rows, GateUpProblem.outputs, GateUpProblem.features))


class Down(_Projection):
    def __init__(self, rows, quant_in=False):
        if type(quant_in) is not bool or not supports_projection_rows(rows):
            raise PolyUnsupported("invalid local Down configuration")
        role = "local_down_bf16" if quant_in else "local_down_fp8"
        super().__init__(projection_problem(role, rows, DownProblem.outputs, DownProblem.features))


class DownWorkspace(MulticastWorkspace):
    """Collectively construct once on a dedicated TP4 stream before graph capture."""

    def __init__(self, group):
        super().__init__(group, DOWN_LAYOUT)
        self.group = group
        # All ranks use the same identifier even with different virtual mappings.
        token = torch.tensor(self.local, device=self.buffer.device)
        torch.distributed.broadcast(token, src=torch.distributed.get_global_rank(group, 0), group=group)
        self.vote_id = token.item()
        self.reserved = [(base, base + self.buffer.nbytes) for base in self.peers]
        self.reserved.append((self.counter.data_ptr(), self.counter.data_ptr() + self.counter.nbytes))


class DownAllReduce(_Projection):
    """All ranks must launch identical row counts in the same order on the workspace stream."""

    def __init__(self, rows, workspace, quant_in=True):
        if not isinstance(workspace, DownWorkspace) or workspace.stream != torch.cuda.current_stream():
            raise ValueError("Expected DownWorkspace on the current CUDA stream")

        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("construct Down all-reduce before capture")
        if type(rows) is not int or not 1 <= rows <= DOWN_LAYOUT.capacity or type(quant_in) is not bool:
            raise PolyUnsupported("invalid Down all-reduce configuration")
        role = "down_bf16" if quant_in else "down_fp8"
        problem = projection_problem(role, rows, DownProblem.outputs, DownProblem.features)
        super().__init__(problem, workspace)
