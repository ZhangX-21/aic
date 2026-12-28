"""Independent TP4 BF16 sum on a dedicated SM100 stream."""

import torch

from aic.core.codegen.nvgpu.sm100.communication.lowering import MulticastLayout
from aic.core.implementations import implementations
from aic.targets.nvgpu.sm100 import oneshot  # noqa: F401
from aic.problems.communication.oneshot_ar import OneShotProblem
from .multicast import MulticastWorkspace
from aic.sched.nvgpu.sm100.communication.oneshot_ar import MAX_ROWS, TP4_WIDTH, WORLD


def _byte_range(tensor):
    """Half-open address range of a contiguous tensor, including its view offset."""
    start = tensor.data_ptr()
    return start, start + tensor.numel() * tensor.element_size()


def _overlap(left, right):
    return left[0] < right[1] and right[0] < left[1]


class Workspace(MulticastWorkspace):
    def __init__(self, group):
        super().__init__(group, MulticastLayout(WORLD, MAX_ROWS, TP4_WIDTH))


class OneShotAr:
    """Run on every rank in the same order with matching row counts."""

    def __init__(self, rows, width, workspace):
        if not isinstance(workspace, Workspace) or workspace.stream != torch.cuda.current_stream():
            raise ValueError("Expected OneShot workspace on the current CUDA stream")
        self.workspace = workspace
        kernel = implementations.bind(
            "oneshot_ar", backend="nvgpu", route="kernel", exact=True,
            problem=OneShotProblem(rows, width, WORLD), capacity=MAX_ROWS,
            targets=workspace.targets, local=workspace.local,
        )
        if kernel is None:
            raise ValueError("no implementation for OneShot")
        self.plan, self.module, self.launch = kernel.plan, kernel.module, kernel

    def __call__(self, x, out):
        ws = self.workspace
        if torch.cuda.current_stream() != ws.stream:
            raise ValueError("OneShot requires the workspace stream")
        p = self.plan.problem
        for tensor in (x, out):
            if (not isinstance(tensor, torch.Tensor) or tensor.device != ws.stream.device
                    or tensor.dtype != torch.bfloat16 or tensor.shape != (p.rows, p.width)
                    or tensor.layout != torch.strided or not tensor.is_contiguous() or tensor.is_neg()
                    or not tensor.data_ptr() or tensor.data_ptr() % 16):
                raise ValueError("Expected contiguous 16-byte aligned BF16 buffers on the workspace device")
        source, target = _byte_range(x), _byte_range(out)
        for reserved in (_byte_range(ws.buffer), _byte_range(ws.counter)):
            if _overlap(source, reserved) or _overlap(target, reserved):
                raise ValueError("OneShot buffers must not alias the multicast workspace")
        if source != target and _overlap(source, target):
            raise ValueError("OneShot does not support partial overlap")
        self.launch([x, out, ws.counter])
        return out
