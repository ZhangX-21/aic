"""Standalone SM100 HCA partial scores for trusted six-token V4 metadata."""
import os

import torch

from aic.module.runtime import ColdCapture
from aic.problems.hca.core import CoreProblem, DEFAULT_LAYOUT


class Partial:
    """Pass mode-1 buffers and a sync word array to update only the late tiles."""

    def __init__(self, *, first_only=False, layout=DEFAULT_LAYOUT):
        self.first_only = first_only
        self.layout = layout
        self.stream = torch.cuda.current_stream()
        if torch.cuda.get_device_capability() != (10, 0):
            raise ValueError("SM100 required")
        self.cache = {}

    def _launcher(self, problem, late, frequencies, *, metadata_ready=False):
        if late and problem.tiles == 19 and metadata_ready is not True:
            raise ValueError("unsupported Flash late update without ready metadata")
        mode = 2 if late else int(bool(self.first_only))
        key = problem, mode, frequencies
        if key not in self.cache:
            if torch.cuda.is_current_stream_capturing():
                raise ColdCapture("warm up Partial before capture")
            from aic.core.implementations import implementations
            from aic.targets.nvgpu.sm100.hca import partial_binding  # noqa: F401
            from aic.importer.hca.partial import import_partial

            regions = os.getenv("AIC_COMPUTE_REGIONS") == "1"
            source = import_partial(problem, mode, frequencies, regions=regions)
            launch = implementations.bind("hca_partial", backend="nvgpu", route="kernel",
                                          exact=True, source=source, mode=mode, regions=regions,
                                          metadata_ready=metadata_ready)
            if launch is None:
                raise ValueError("no standalone HCA partial implementation")
            self.cache[key] = launch
        return self.cache[key]

    def __call__(self, q, kv, ext, index, lengths, extra_index, extra_lengths, freqs, positions,
                 out=None, sync=None, *, metadata_ready=False):
        """Flash late updates require immutable lengths and positions.

        Pass metadata_ready=True only when extra_lengths and positions are
        complete before the predecessor can signal PDL, including each
        graph replay. Cache data and sync words still wait for completion.
        """
        if torch.cuda.current_stream() != self.stream:
            raise ValueError("wrong Partial stream")
        if (kv.ndim != 2 or ext.ndim != 2 or freqs.ndim != 2 or not len(freqs)
                or not kv.numel() or not ext.numel()):
            raise ValueError("invalid cache or frequencies")
        problem = CoreProblem(len(kv), kv.size(1), len(ext), ext.size(1), self.layout)
        specs = [(q, (6, 16, 512), torch.bfloat16), (kv, kv.shape, torch.uint8),
                 (ext, ext.shape, torch.uint8), (index, (6, 128), torch.int32),
                 (lengths, (6,), torch.int32), (extra_index, (6, problem.layout[2]), torch.int32),
                 (extra_lengths, (6,), torch.int32), (freqs, (len(freqs), 64), torch.float32),
                 (positions, (6,), torch.int64)]
        shapes = ((6, problem.tiles, 16, 512), (6, problem.tiles, 16), (6, problem.tiles, 16))
        late = sync is not None
        if late != (out is not None):
            raise ValueError("expected both mode-1 output and sync")
        if late:
            if len(out) != 3 or sync.ndim != 1 or len(sync) < 14:
                raise ValueError("invalid late buffers")
            specs.extend((t, shape, torch.float32) for t, shape in zip(out, shapes))
            specs.append((sync, sync.shape, torch.int32))
        ranges = []
        for i, (t, shape, dtype) in enumerate(specs):
            if (t.device != self.stream.device or t.shape != shape or t.dtype != dtype
                    or not t.is_contiguous() or t.is_neg() or t.data_ptr() % 16):
                raise ValueError(f"invalid Partial argument {i}")
            start = t.data_ptr()
            end = start + t.nbytes
            if i >= 9 and any(start < hi and lo < end for lo, hi in ranges):
                raise ValueError("overlapping Partial buffers")
            ranges.append((start, end))
        launch = self._launcher(problem, late, len(freqs), metadata_ready=metadata_ready)
        if not late:
            out = tuple(torch.empty(shape, device=q.device, dtype=torch.float32) for shape in shapes)
        args = [kv, ext, index, extra_index, lengths, extra_lengths, q, freqs, positions, *out]
        if late:
            args.append(sync)
        launch(args)
        return out
