"""Standalone BF16 attention scores, before scaling and softmax."""
import os

import torch

from aic.problems.hca.qk import QkProblem


class QkScores:
    """Construct outside capture. Run on the creation stream with packed tiles."""

    def __init__(self, BT=64, H=16, D=512):
        if any(type(v) is not int or v <= 0 for v in (BT, H, D)):
            raise ValueError("expected positive static integer dimensions")
        self.problem = QkProblem(BT, H, D)
        self.stream = torch.cuda.current_stream()
        if torch.cuda.get_device_capability() != (10, 0):
            raise ValueError("SM100 required")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("construct QkScores before graph capture")
        from aic.core.implementations import implementations
        from aic.targets.nvgpu.sm100.hca import qk  # noqa: F401  register QK
        from aic.importer.hca.qk import import_qk

        regions = os.getenv("AIC_COMPUTE_REGIONS") == "1"
        source = import_qk(self.problem, regions=regions)
        self.launch = implementations.bind("hca_qk", backend="nvgpu", route="kernel",
                                           exact=True, source=source, regions=regions)
        if self.launch is None:
            raise ValueError("no QK implementation")

    def __call__(self, kv, q):
        if torch.cuda.current_stream() != self.stream:
            raise ValueError("wrong QK stream")
        p = self.problem
        for tensor, rows in ((kv, p.keys), (q, p.heads)):
            if (tensor.device != self.stream.device or tensor.dtype != torch.bfloat16
                    or tensor.shape != (rows, p.width) or not tensor.is_contiguous()
                    or tensor.is_neg() or tensor.data_ptr() % 16):
                raise ValueError("expected aligned contiguous BF16 tiles")
        scores = torch.empty(p.keys, p.heads, device=kv.device, dtype=torch.float32)
        self.launch([kv, q, scores])
        return scores
