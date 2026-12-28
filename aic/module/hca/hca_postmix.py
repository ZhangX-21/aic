"""Standalone HCA postmix with inverse RoPE and block-scaled FP8 output."""
import os

import torch

from aic.module.runtime import ColdCapture
from aic.problems.hca.postmix import HcaPostmixProblem


class PostmixQuant:
    """Use preloaded static mix weights and valid positions on the creation stream."""

    def __init__(self, groups=8, group_major=True, grid=None):
        self.stream = torch.cuda.current_stream()
        if torch.cuda.get_device_capability() != (10, 0):
            raise ValueError("SM100 required")
        self.sms = torch.cuda.get_device_properties(self.stream.device).multi_processor_count
        self.groups = groups
        self.group_major = group_major
        self.grid = grid
        self.cache = {}

    def __call__(self, o, mix, freqs, positions):
        if self.stream != torch.cuda.current_stream():
            raise ValueError("wrong Postmix stream")
        if o.ndim != 3 or freqs.ndim != 2 or not len(freqs):
            raise ValueError("invalid input rank or empty frequencies")
        specs = ((o, (len(o), 64, 512), torch.bfloat16), (mix, (64, 64), torch.bfloat16),
                 (freqs, (len(freqs), 64), torch.float32), (positions, (len(o),), torch.int64))
        for x, shape, dtype in specs:
            if (x.device != self.stream.device or x.shape != shape or x.dtype != dtype
                    or not x.is_contiguous() or x.is_neg() or x.data_ptr() % 16):
                raise ValueError("expected aligned contiguous HCA postmix inputs")
        plan, launch = self.warmup(len(o), len(freqs))
        q = torch.empty(plan.codes, dtype=torch.float8_e4m3fn, device=o.device)
        sf = torch.empty(plan.scales, dtype=torch.uint8, device=o.device)
        launch([o, mix, freqs, positions, q, sf])
        return q, sf

    def warmup(self, rows, frequencies):
        """Bind before a caller starts an effectful attention sequence."""
        if self.stream != torch.cuda.current_stream() or type(frequencies) is not int or frequencies <= 0:
            raise ValueError("invalid Postmix stream or frequency count")
        problem = HcaPostmixProblem(rows, self.groups, self.group_major)
        if (not rows or type(self.groups) is not int or self.groups <= 0 or 64 % self.groups
                or type(self.group_major) is not bool or (self.grid is not None and type(self.grid) is not int)):
            raise ValueError("invalid HCA Postmix geometry")
        key = problem, frequencies, self.grid
        if key not in self.cache:
            if torch.cuda.is_current_stream_capturing():
                raise ColdCapture("warm up Postmix before capture")
            from aic.core.implementations import implementations
            from aic.targets.nvgpu.sm100.hca import postmix_binding  # noqa: F401
            from aic.importer.hca.postmix import import_postmix

            regions = os.getenv("AIC_COMPUTE_REGIONS") == "1"
            source = import_postmix(problem, frequencies, regions=regions)
            bound = implementations.bind("hca_postmix", backend="nvgpu", route="kernel", exact=True,
                                         source=source, regions=regions, sms=self.sms, grid=self.grid)
            if bound is None:
                raise ValueError("no HCA postmix implementation")
            self.cache[key] = bound
        return self.cache[key]
