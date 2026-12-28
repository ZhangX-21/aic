"""Explicit six-token V4 partials with a dedicated TP4 push workspace."""
import torch

from aic.problems.hca.core import CoreProblem, DEFAULT_LAYOUT, FLASH_LAYOUT
from aic.module.communication.combine import CombinePush, CombineWorkspace
from .hca_partial import Partial


class HcaSplit:
    """All ranks must preselect the same path and retain buffers through replay.

    Metadata and positions must be valid before dispatch. The compressor updates
    cache contents in place on side. Flash requires immutable metadata
    ordered on main before run, including every replay. Do not share the workspace with other ops.
    """

    def __init__(self, workspace, side, *, flash=False, metadata_ready=False):
        main = torch.cuda.current_stream()
        if (not isinstance(workspace, CombineWorkspace) or workspace.owner.stream != main
                or side == main or side.device != main.device or torch.cuda.is_current_stream_capturing()):
            raise ValueError("expected a dedicated TP4 workspace and compressor stream")
        if type(flash) is not bool:
            raise ValueError("expected a boolean Flash layout selection")
        if flash and metadata_ready is not True:
            raise ValueError("Flash split requires ready metadata on every replay")
        layout = FLASH_LAYOUT if flash else DEFAULT_LAYOUT
        self.first = Partial(first_only=True, layout=layout)
        with torch.cuda.stream(side):
            self.late = Partial(layout=layout)
        self.push = CombinePush(workspace, 2 + layout[2] // 64, 6, 128)

    def prepare(self, kv, ext, index, lengths, extra_index, extra_lengths, freqs, positions, sink, sync,
                *, side, layout, scale, eps, tokens_per_req, pages, protected=()):
        from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout

        geometry = self.first.layout
        flash = geometry == FLASH_LAYOUT
        if (side != self.late.stream or layout != KVLayout.V4 or pages != (*geometry[:2], 584, 584)
                or scale not in (1.0 / 512 ** .5, 512 ** -.5) or eps != 1e-6 or tokens_per_req != 6
                or kv.ndim != 2 or ext.ndim != 2):
            raise ValueError("unsupported V4 split geometry")
        if flash:
            if (kv.dtype != torch.float8_e4m3fn or ext.dtype != torch.float8_e4m3fn
                    or kv.size(1) != layout.page_bytes(geometry[0]) or ext.size(1) != layout.page_bytes(geometry[1])):
                raise ValueError("invalid Flash cache storage")
            kv, ext = kv.view(torch.uint8), ext.view(torch.uint8)
        inputs = (kv, ext, index, lengths, extra_index, extra_lengths, freqs, positions)
        self.prepare_inputs(inputs, sink, sync, protected)
        return inputs

    def prepare_inputs(self, inputs, sink, sync, protected=()):
        """Validate and bind both producer streams and the push before the first launch."""
        ws = self.push.comm
        geometry = self.first.layout
        side = self.late.stream
        flash = geometry == FLASH_LAYOUT
        kv, ext, _, _, _, _, freqs, _ = inputs
        if (torch.cuda.current_stream() != self.first.stream or sync.ndim != 1 or len(sync) < 14
                or kv.ndim != 2 or ext.ndim != 2 or not kv.numel() or not ext.numel()
                or freqs.ndim != 2 or not len(freqs)):
            raise ValueError("invalid split inputs")
        specs = ((kv.shape, torch.uint8), (ext.shape, torch.uint8), ((6, 128), torch.int32),
                 ((6,), torch.int32), ((6, geometry[2]), torch.int32), ((6,), torch.int32),
                 ((len(freqs), 64), torch.float32), ((6,), torch.int64),
                 ((16,), torch.float32), (sync.shape, torch.int32))
        for x, (shape, dtype) in zip((*inputs, sink, sync), specs, strict=True):
            if (x.device != ws.counter.device or x.shape != shape or x.dtype != dtype
                    or not x.is_contiguous() or x.is_neg() or not x.data_ptr() or x.data_ptr() % 16):
                raise ValueError("invalid split operand")
        reserved = [(x.data_ptr(), x.data_ptr() + x.nbytes) for x in (*ws.workspaces, ws.counter)]
        for i, x in enumerate((sync, *inputs, sink, *protected)):
            if x.device != sync.device or not x.is_contiguous():
                raise ValueError("invalid protected tensor")
            start = x.data_ptr()
            if any(start < hi and lo < start + x.nbytes for lo, hi in reserved):
                raise ValueError("overlapping split workspace")
            if i == 0:
                reserved.append((start, start + x.nbytes))
        if flash:
            # Protected model buffers may include the original FP8 view of kv.
            # Check writable caches against each other and the read operands only.
            for cache, readers in ((kv, (ext, *inputs[2:], sink)), (ext, (*inputs[2:], sink))):
                start = cache.data_ptr()
                for reader in readers:
                    if start < reader.data_ptr() + reader.nbytes and reader.data_ptr() < start + cache.nbytes:
                        raise ValueError("overlapping Flash cache operands")
        problem = CoreProblem(*kv.shape, *ext.shape, geometry)
        self.first._launcher(problem, False, len(freqs))
        with torch.cuda.stream(side):
            self.late._launcher(problem, True, len(freqs), metadata_ready=flash)
        self.push._launcher(6)

    def run(self, q, inputs, sink, sync, after_first=None):
        main, side = self.first.stream, self.late.stream
        # All metadata producers must be ordered on main before run on every
        # replay. The side wait fences those writes even for inactive tiles
        # that inspect immutable positions and lengths before their PDL wait.
        ready = main.record_event()
        parts = self.first(q, *inputs)
        gate = after_first() if after_first is not None else None
        side.wait_event(ready)
        with torch.cuda.stream(side):
            self.late(q, *inputs, out=parts, sync=sync,
                      metadata_ready=self.late.layout == FLASH_LAYOUT)
        for t in (q, *parts, *inputs, sync):
            t.record_stream(side)
        late = sync, inputs[5], inputs[7], 6, 128
        return self.push(*parts, sink, late), gate
