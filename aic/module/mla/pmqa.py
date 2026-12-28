"""Paged FP8 indexer logits for SM100."""
import os
from .mla_decode import ColdCapture

import torch

from aic.core.implementations import implementations
from aic.targets.nvgpu.linalg import read_linalg
from aic.targets.nvgpu.sm100.pmqa import _maps
from aic.problems.mla.pmqa import PmqaProblem
from aic.sched.nvgpu.sm100.mla.pmqa import validate_occupancy
from aic.importer.mla.pmqa import import_pmqa


class PagedMqaLogits:
    """Write valid columns only. Lengths and page indices are trusted."""

    def __init__(self, occupancy=None):
        self.stream = torch.cuda.current_stream()
        self.device = self.stream.device
        self.sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        validate_occupancy(occupancy)
        self.occupancy = occupancy
        self.cache = {}

    def __call__(self, q, kv, w, ctx, bt, out):
        launch, args, blobs = self.bind(q, kv, w, ctx, bt, out)
        launch(args, blobs)
        return out

    def bind(self, q, kv, w, ctx, bt, out):
        if torch.cuda.current_stream() != self.stream or torch.cuda.get_device_capability() != (10, 0):
            raise ValueError("requires the original SM100 stream")
        for x, dtype, align in ((q, torch.float8_e4m3fn, 16), (kv, torch.uint8, 16),
                                (w, torch.float32, 4), (ctx, torch.int32, 4),
                                (bt, torch.int32, 4), (out, torch.float32, 4)):
            if (not isinstance(x, torch.Tensor) or x.device != self.device or x.layout != torch.strided
                    or x.dtype != dtype or x.is_neg() or not x.data_ptr() or x.data_ptr() % align
                    or (x is not bt and not x.is_contiguous())):
                raise ValueError("invalid paged MQA tensor")
        if out.ndim != 2 or bt.ndim != 2:
            raise ValueError("expected matrices")
        n, width = out.shape
        if (not 1 <= n <= 32 or not 1 <= width <= 2**20 or q.shape != (n, 1, 64, 128)
                or kv.shape[1:] != (64, 1, 132) or not kv.size(0)
                or w.shape != (n, 64) or ctx.shape != (n,) or bt.shape[0] != n
                or bt.size(1) * 64 < width or bt.stride(1) != 1):
            raise ValueError("invalid paged MQA geometry")
        # Independent storage wrappers can still address overlapping bytes.
        start = out.data_ptr()
        end = start + out.nbytes
        for x in (q, kv, w, ctx):
            addr = x.data_ptr()
            if addr < end and start < addr + x.nbytes:
                raise ValueError("output overlaps input")
        # Only live row intervals count, including a broadcast row at stride zero.
        row = bt.data_ptr()
        step = bt.stride(0) * bt.element_size()
        size = bt.size(1) * bt.element_size()
        for _ in range(n):
            if row >= end:
                break
            if start < row + size:
                raise ValueError("output overlaps page table")
            row += step
        problem = PmqaProblem(n, width, bt.size(1) if n == 1 else bt.stride(0), width)
        key = problem, self.occupancy
        if key not in self.cache:
            if torch.cuda.is_current_stream_capturing():
                raise ColdCapture("warm up paged MQA before capture")
            source = import_pmqa((q, kv, w, ctx, bt, out), regions=os.getenv("AIC_COMPUTE_REGIONS") == "1")
            bound = implementations.bind("pmqa", backend="nvgpu", route="kernel", exact=True,
                                         program=read_linalg(source), problem=problem,
                                         sms=self.sms, occupancy=self.occupancy)
            if bound is None:
                raise ValueError("unsupported PMQA graph")
            self.cache[key] = bound
        plan, launch = self.cache[key]
        blobs = (_maps(q.data_ptr(), kv.data_ptr(), n, kv.size(0), q.device),) if plan.persistent else ()
        return launch, [q, kv, w, ctx, bt, out], blobs

    def run(self, q, kv, w, context_lens, table, metadata, width, *, clean_logits, library):
        """Use the supplied DeepGEMM operation when the caller requires clean padding."""
        if clean_logits:
            return library(q, kv, w, context_lens, table, metadata, width, clean_logits=True)
        if (type(width) is not int or not 1 <= width <= 2**20 or q.ndim != 4
                or not 1 <= q.size(0) <= 32 or context_lens.shape != (q.size(0), 1)):
            raise ValueError("invalid next-token logits shape")
        out = torch.empty(q.size(0), width, device=self.device, dtype=torch.float32)
        return self(q, kv, w, context_lens.view(-1), table, out)
