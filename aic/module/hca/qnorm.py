"""Standalone fused HCA query normalization, expansion and key cache write."""
import torch

from aic.targets.nvgpu.sm100.down import encode_tensormaps
from .hca_input import bind_rows
from aic.problems.hca.qkv_prep import QkvPrepProblem
from .qkv_prep import QkvPrep


class QNormUp:
    """Construct before capture. Positions and cache slots follow QkvPrep."""

    def __init__(self, rows, stride, q_eps=1e-6, kv_eps=1e-6):
        self.layout = QkvPrepProblem(rows, 1024, stride)
        self.prep = QkvPrep(1024, q_eps, kv_eps)
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("build QNormUp before graph capture")
        self.plan, self.module, self.launch = bind_rows("hca_qnorm", self.layout, self.prep.eps)
        self.maps = {}

    def __call__(self, x, qw, kw, freqs, positions, loc, cache, weight, scales):
        self.prep.validate(x, qw, kw, freqs, positions, loc, cache)
        m, n, k = self.layout.tokens, self.plan.problem.outputs, self.layout.hidden
        if x.shape[0] != m or x.stride(0) != self.layout.stride:
            raise ValueError("query layout differs from compiled plan")
        fp8 = torch.float8_e4m3fn
        for a, dtype, shape in ((weight, fp8, (n, k)), (scales, torch.uint8, (n, k // 32))):
            if (a.device != x.device or a.dtype != dtype or a.shape != shape or a.is_neg()
                    or not a.is_contiguous() or a.data_ptr() % 16):
                raise ValueError("invalid query projection operand")
            if a.data_ptr() < cache.data_ptr() + cache.numel() and cache.data_ptr() < a.data_ptr() + a.numel():
                raise ValueError("projection overlaps cache")
        key = x.data_ptr(), weight.data_ptr(), scales.data_ptr()
        if key not in self.maps:
            if len(self.maps) >= 64:
                self.maps.clear()
            self.maps[key] = encode_tensormaps(m, n, k, key, self.plan.schedule.tile_rows)
        y = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
        q = torch.empty((m, k), device=x.device, dtype=fp8)
        sf = torch.empty((m, k // 32), device=x.device, dtype=torch.uint8)
        self.launch([y, x, qw, q, sf, kw, freqs, positions, loc, cache], (self.maps[key],))
        return y, q, sf
