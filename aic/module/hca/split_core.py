"""Experimental T6 TP4 path for trusted, ready, 18-tile V4 inputs."""
import torch

from .projection import Gate, QUp, WoB
from .hca_split import HcaSplit
from .hca_postmix import PostmixQuant
from .woa import WoA


class SplitCore:
    """Use a dedicated collective workspace with the same calls on all ranks."""

    def __init__(self, workspace):
        self.main = torch.cuda.current_stream()
        sms = torch.cuda.get_device_properties(self.main.device).multi_processor_count
        if workspace.owner.stream != self.main or workspace.counter.numel() + 6 > sms:
            raise ValueError("reserve space for six late producers on the workspace device")
        self.side = torch.cuda.Stream()
        self.split = HcaSplit(workspace, self.side)
        self.post = PostmixQuant()
        self.sync = torch.zeros(24, device=self.main.device, dtype=torch.int32)

    def validate(self, metadata, sink, mix, tensors):
        """Reject non-V4 geometry and writable aliases before entering a collective."""
        if len(metadata) != 8 or metadata[4].shape != (6, 1024):
            raise ValueError("expected 18 tiles with 1024 compressed indices")
        if mix.shape != (64, 64) or mix.dtype != torch.bfloat16:
            raise ValueError("invalid mixing matrix")
        if any(t.layout != torch.strided or t.is_neg() or not t.data_ptr() or t.data_ptr() % 16
               for t in (mix, *tensors)):
            raise ValueError("expected aligned local SplitCore inputs")
        self.split.prepare_inputs(metadata, sink, self.sync, (mix, *tensors))
        self.post.warmup(6, len(metadata[-2]))

    def __call__(self, q, metadata, sink, mix):
        if torch.cuda.current_stream() != self.main:
            raise ValueError("wrong SplitCore stream")
        self.validate(metadata, sink, mix, (q,))
        return self._run(q, metadata, sink, mix)

    def _run(self, q, metadata, sink, mix):
        try:
            out, _ = self.split.run(q, metadata, sink, self.sync)
            freqs, positions = metadata[-2:]
            codes, scales = self.post(out, mix, freqs, positions)
        finally:
            self.main.wait_stream(self.side)
        return out, codes, scales


class SplitLayer:
    """Q Up through WoB. Keep inputs and immutable weights live through replay."""

    def __init__(self, workspace):
        self.core = SplitCore(workspace)
        self.query = QUp(6)
        self.woa = WoA(6)
        self.gate = Gate(6)
        self.wob = WoB(6)
        self.gate_stream = torch.cuda.Stream()

    def __call__(self, x, sf, metadata, sink, mix, query, gate, woa, wob):
        main = self.core.main
        if torch.cuda.current_stream() != main:
            raise ValueError("wrong SplitLayer stream")
        self.core.validate(metadata, sink, mix, (x, sf, *query, *gate, *woa, *wob))
        for pair, n, k in ((query, 8192, 1024), (gate, 2048, 1024), (woa, 2048, 4096), (wob, 4096, 2048)):
            weight, scales = pair
            if (weight.shape != (n, k) or weight.dtype != torch.float8_e4m3fn
                    or scales.shape != (n, k // 32) or scales.dtype != torch.uint8):
                raise ValueError("invalid SplitLayer projection")
        self.woa._weight_map(woa[0])
        q = self.query(x, *query, sf).view(6, 16, 512)
        self.gate_stream.wait_stream(main)
        try:
            with torch.cuda.stream(self.gate_stream):
                factors = self.gate(x, *gate, sf)
            out, codes, scales = self.core._run(q, metadata, sink, mix)
            projected = self.woa.project_postmix(codes, scales, *woa)
        finally:
            main.wait_stream(self.gate_stream)
        factors.record_stream(main)
        result = self.wob(projected, *wob, gate=factors)
        return q, out, codes, scales, projected, result
