"""Stream-bound TP4 HCA for ordinary and late tokens with trusted GPU metadata."""
import os

import torch

from aic.problems.hca.core import CoreProblem
from aic.module.communication.combine import CombineWorkspace


class Core:
    """One workspace per stream. All ranks must submit identical collective sequences."""

    def __init__(self, workspace: CombineWorkspace):
        if torch.cuda.current_stream() != workspace.owner.stream:
            raise ValueError("initialize core on the workspace stream")
        self.ws = workspace
        self.cache = {}
        self.epoch = torch.zeros(1, dtype=torch.int64, device=workspace.counter.device)

    def _launcher(self, problem, with_mix, frequencies):
        key = (problem, with_mix, frequencies)
        if key not in self.cache:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("warm up core before graph capture")
            from aic.core.implementations import implementations
            from aic.targets.nvgpu.sm100.hca import core_binding  # noqa: F401
            from aic.importer.hca.core import import_core

            ws = self.ws
            regions = os.getenv("AIC_COMPUTE_REGIONS") == "1"
            source = import_core(problem, frequencies, ws.counter.numel(), ws.rank,
                                 late=with_mix, regions=regions)
            sms = torch.cuda.get_device_properties(ws.counter.device).multi_processor_count
            bound = implementations.bind("hca_core", backend="nvgpu", route="kernel", exact=True,
                                         source=source, rank=ws.rank, late=with_mix, regions=regions,
                                         slot_bytes=ws.max_push_size, sms=sms)
            if bound is None:
                raise ValueError("no HCA core implementation")
            self.cache[key] = bound
        return self.cache[key]

    def __call__(self, q, kv, ext, index, lengths, extra_index, extra_lengths, freqs, positions, sink, sync, *,
                 mix=None, side=None):
        ws = self.ws
        if torch.cuda.current_stream() != ws.owner.stream:
            raise ValueError("wrong core stream")
        if (kv.ndim != 2 or ext.ndim != 2 or not kv.numel() or not ext.numel()
                or freqs.ndim != 2 or not len(freqs)):
            raise ValueError("invalid cache or frequencies")
        if sync.ndim != 1 or len(sync) < 14:
            raise ValueError("invalid sync")
        specs = ((sync, sync.shape, torch.int32), (q, (6, 16, 512), torch.bfloat16),
                 (kv, kv.shape, torch.uint8), (ext, ext.shape, torch.uint8),
                 (index, (6, 128), torch.int32), (lengths, (6,), torch.int32),
                 (extra_index, (6, 1024), torch.int32), (extra_lengths, (6,), torch.int32),
                 (freqs, (len(freqs), 64), torch.float32), (positions, (6,), torch.int64),
                 (sink, (16,), torch.float32))
        if mix is not None:
            if side is None or side == ws.owner.stream or side.device != q.device:
                raise ValueError("late path requires a distinct local stream")
            specs += ((mix, (64, 64), torch.bfloat16),)
        elif side is not None:
            raise ValueError("missing mix weights")
        reserved = [(x.data_ptr(), x.data_ptr() + x.nbytes) for x in (*ws.workspaces, ws.counter, self.epoch)]
        for tensor, shape, dtype in specs:
            if (tensor.device != ws.counter.device or tensor.shape != shape or tensor.dtype != dtype
                    or not tensor.is_contiguous() or tensor.is_neg() or tensor.data_ptr() % 16):
                raise ValueError("invalid core tensor")
            start = tensor.data_ptr()
            end = start + tensor.nbytes
            if any(start < high and low < end for low, high in reserved):
                raise ValueError("input overlaps writable state")
            if tensor is sync:
                reserved.append((start, end))
        launch, producer = self._launcher(CoreProblem(*kv.shape, *ext.shape), mix is not None, len(freqs))
        stats = (6, 18, 16)
        parts = [torch.empty(shape, device=q.device, dtype=torch.float32)
                 for shape in ((*stats, 512), stats, stats)]
        out = torch.empty(6, 64, 512, device=q.device, dtype=torch.bfloat16)
        inputs = [kv, ext, index, extra_index, lengths, extra_lengths, q, freqs, positions, *parts]
        args = [*inputs, sink, out, *ws.workspaces, ws.workspaces[ws.rank], ws.counter,
                sync, extra_lengths, positions, self.epoch]
        if producer is None:
            launch(args)
            return out, *parts

        quant = torch.empty((8, 6, 4096), dtype=torch.float8_e4m3fn, device=q.device)
        scales = torch.empty((128, 128), dtype=torch.uint8, device=q.device)
        main = ws.owner.stream
        side.wait_stream(main)
        # In a graph both branches depend only on the fork. Record the
        # persistent grid first so its startup overlaps the short producer.
        # Lowering reserves six SMs for the independent producers. Eager
        # execution submits them first even under CUDA_LAUNCH_BLOCKING.
        capture = torch.cuda.is_current_stream_capturing()
        try:
            if capture:
                launch([*args, mix, quant, scales])
            with torch.cuda.stream(side):
                producer([*inputs, sync])
            if not capture:
                launch([*args, mix, quant, scales])
        finally:
            main.wait_stream(side)
        return out, quant, scales
