"""MXFP8 decode. Plans contain no model weights."""

import torch

from aic.sched.nvgpu.sm100.projection.schedule import supports_projection_rows
from aic.sched.nvgpu.target import supports_sm100_decode

from .projection import Down, DownAllReduce, GateUp
from .situ_quant import SituQuant


class DenseMLP:
    """Compile once per device and row count before graph capture."""

    def __init__(self, rows, *, fast_activation=False):
        self._init_gate_up(rows, fast_activation)
        self.down = Down(rows)

    def _init_gate_up(self, rows, fast_activation):
        self.gate_up = GateUp(rows)
        self.activation = SituQuant(rows, fast_activation=fast_activation)

    @staticmethod
    def supports(x, w1, s1, w2, s2):
        if (not isinstance(x, torch.Tensor) or x.ndim != 2 or not supports_projection_rows(x.shape[0])
                or not x.is_cuda or torch.cuda.current_device() != x.device.index
                or not supports_sm100_decode(torch.cuda.get_device_capability(x.device))):
            return False
        fp8 = torch.float8_e4m3fn
        for tensor, shape, dtype in (
            (x, (x.shape[0], 4096), torch.bfloat16),
            (w1, (7168, 4096), fp8), (s1, (7168, 128), torch.uint8),
            (w2, (4096, 3584), fp8), (s2, (4096, 112), torch.uint8),
        ):
            if (not isinstance(tensor, torch.Tensor) or tensor.device != x.device or tensor.shape != shape
                    or tensor.dtype != dtype or tensor.layout != torch.strided or not tensor.is_contiguous()
                    or tensor.is_neg() or not tensor.data_ptr() or tensor.data_ptr() % 16):
                return False
        return True

    def __call__(self, x, w1, s1, w2, s2):
        if not self.supports(x, w1, s1, w2, s2):
            raise ValueError("unsupported SM100 decode MLP inputs")
        codes, scales = self.activation(self.gate_up(x, w1, s1))
        return self.down(codes, w2, s2, scales)


class DenseMLPTP4(DenseMLP):
    """Collective decode with rank-local weights and a dedicated Down workspace."""

    def __init__(self, rows, workspace, *, fast_activation=False):
        self.down = DownAllReduce(rows, workspace, quant_in=False)
        self._init_gate_up(rows, fast_activation)
