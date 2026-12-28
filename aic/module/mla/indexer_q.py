"""Standalone SM100 MLA indexer query preparation."""
import os

import torch

from aic.backend import compile_fused
from aic.core.errors import LinalgUnsupported
from aic.importer import UnsupportedOp
from aic.importer.mla.decode import indexer_q_prepare, prepare_q_graph  # noqa: F401
from aic.sched.strategy import CompileMode, compile_mode


class IndexerQ:
    """Supply ready frequencies and trusted ready positions. Warm on the replay stream before capture."""

    def __init__(self, weight_scale):
        self.scale = float(weight_scale)
        self.cache = {}

    def bind(self, q, weight, frequencies, positions):
        device = torch.device("cuda", torch.cuda.current_device())
        for x, dtype, alignment in ((q, torch.bfloat16, 8), (weight, torch.bfloat16, 2),
                                    (frequencies, torch.float32, 16), (positions, torch.int64, 8)):
            if (not isinstance(x, torch.Tensor) or x.device != device or x.dtype != dtype
                    or x.layout != torch.strided or x.is_neg() or not x.data_ptr() or x.data_ptr() % alignment):
                raise ValueError("invalid indexer input")
        if q.ndim != 3 or q.size(2) != 128 or not q.is_contiguous():
            raise ValueError("expected contiguous BF16 queries of width 128")
        m, h, _ = q.shape
        if weight.shape != (m, h) or weight.stride(1) != 1:
            raise ValueError("invalid head weights")
        if (frequencies.ndim != 2 or frequencies.size(1) != 64 or frequencies.size(0) > 2**31
                or not frequencies.is_contiguous() or positions.shape != (m,) or not positions.is_contiguous()):
            raise ValueError("invalid rotation table or positions")
        if (compile_mode() == CompileMode.POLY or os.getenv("AIC_FUSE", "1") != "1"
                or os.getenv("AIC_MLIR_PRE") == "1"):
            return None
        key = (device, torch.cuda.current_stream(), m, h, weight.stride(0), frequencies.size(0),
               self.scale, os.getenv("AIC_CHIP"), os.getenv("AIC_EB_INDEXER_POLICY"))
        if key not in self.cache:
            if torch.cuda.is_current_stream_capturing():
                return None  # The caller still owns the complete fused operation.
            try:
                # AOTAutograd orders placeholders by first use in the graph.
                inputs = q, frequencies, positions, weight
                run = compile_fused(prepare_q_graph(self.scale), inputs, "indexer_q_prepare", policy_scalar=self.scale)
                self.cache[key] = None if run is None else lambda q, w, f, p: run(q, f, p, w)
            except (UnsupportedOp, LinalgUnsupported, ImportError):
                return None
        return self.cache[key]

    def __call__(self, *args):
        run = self.bind(*args)
        if run is None:
            raise LinalgUnsupported("indexer Q requires the AIC compute dialect and a supported Direct plan")
        return tuple(run(*args))
