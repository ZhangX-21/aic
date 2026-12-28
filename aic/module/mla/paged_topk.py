"""Decode TopK for trusted lengths and page IDs on SM100."""
import os
from functools import lru_cache
from threading import Lock

import torch

from .mla_decode import ColdCapture
from aic.core.errors import PolyUnsupported
from aic.core.implementations import implementations
from aic.targets.nvgpu.linalg import read_linalg
from aic.targets.nvgpu.sm100.paged_topk import bind_paged_topk  # noqa: F401
from aic.problems.mla.topk import PagedTopkProblem
from aic.importer.mla.paged_topk import import_paged_topk
from aic.sched.nvgpu.sm100.mla.topk import supports_topk


def build(p, inputs, budget, ni, nl):
    source = import_paged_topk(inputs, ni, nl, regions=os.getenv("AIC_COMPUTE_REGIONS") == "1")
    return implementations.bind("paged_topk", backend="nvgpu", route="kernel", exact=True,
                                program=read_linalg(source), problem=p, device=inputs[0].device,
                                ni=ni, nl=nl, budget=budget)


def _signature(t):
    if t.layout != torch.strided:
        return None
    # All supported operands and cluster scratch use four-byte elements.
    available = t.untyped_storage().nbytes() // 4 - t.storage_offset()
    return t.shape, t.stride(), t.dtype, t.device, t.is_neg(), available, t.data_ptr()


class TopkPaged:
    """One stream per instance. Warm up before capture and keep scratch alive during replay."""

    def __init__(self, num_init=0, num_local=0):
        if any(type(x) is not int or not 0 <= x <= 131392 for x in (num_init, num_local)):
            raise ValueError("invalid forced token count")
        self._mask = num_init, num_local
        self._cache = {}
        self._bind_lock = Lock()
        self._stream = None
        self._max_split = None

    @staticmethod
    @lru_cache(maxsize=128)
    def _geometry(device, rows, width, score_stride, table_stride):
        # Device capability and supported geometry are stable across allocations.
        problem = PagedTopkProblem(rows, width, score_stride, table_stride)
        if supports_topk(problem) and torch.cuda.get_device_capability(device) == (10, 0):
            return problem
        return None

    @staticmethod
    def _problem(scores, lengths, pages, *, binding=False):
        # Validate the same metadata that a deferred launch will compare.
        if scores is None or lengths is None or pages is None:
            return None
        shape, stride, dtype, device, neg, capacity, ptr = scores
        lens_shape, lens_stride, lens_dtype, lens_device, lens_neg, lens_capacity, lens_ptr = lengths
        table_shape, table_stride, table_dtype, table_device, table_neg, table_capacity, table_ptr = pages
        if (device.type != "cuda" or device.index != torch._C._cuda_getDevice()
                or lens_device != device or table_device != device
                or dtype != torch.float32 or lens_dtype != torch.int32 or table_dtype != torch.int32
                or len(shape) != 2 or len(table_shape) != 2 or lens_shape != (shape[0],)
                or stride[1] != 1 or table_stride[1] != 1 or (shape[0] > 1 and lens_stride[0] != 1)
                or table_shape[0] != shape[0] or table_shape[1] * 64 < shape[1]
                or neg or lens_neg or table_neg or not ptr or not lens_ptr or not table_ptr
                or ptr % 16 or lens_ptr % 4 or table_ptr % 4):
            return None
        if (capacity < (shape[0] - 1) * stride[0] + shape[1] or lens_capacity < shape[0]
                or table_capacity < (shape[0] - 1) * table_stride[0] + table_shape[1]):
            # A library fallback would read the same truncated storage.
            if binding:
                raise ValueError("paged TopK input exceeds its storage")
            return None
        return TopkPaged._geometry(device, *shape, stride[0], table_stride[0])

    @staticmethod
    def supports(scores, lengths, page_table):
        return TopkPaged._problem(_signature(scores), _signature(lengths), _signature(page_table)) is not None

    def __call__(self, scores, lengths, page_table):
        return self._launch(*self.bind(scores, lengths, page_table))

    @staticmethod
    def _current_stream():
        # Compare the stream id *and* device without wrapping a new Stream
        # on every bind and launch. Default streams can share a raw handle.
        return torch._C._cuda_getCurrentStream(torch._C._cuda_getDevice())

    def bind(self, scores, lengths, page_table):
        """Keep values mutable, but rebind after replacing storage or changing layout."""
        bound = self.try_bind(scores, lengths, page_table)
        if bound is None:
            raise ValueError("invalid paged TopK inputs")
        return bound

    def try_bind(self, scores, lengths, page_table):
        """Decline unsupported layouts before touching the stream cache."""
        inputs = _signature(scores), _signature(lengths), _signature(page_table)
        p = self._problem(*inputs, binding=True)
        if p is None:
            return None
        stream = self._current_stream()
        bound = self._cache.get(p)
        if self._stream is not None and self._stream != stream:
            raise ValueError("TopK scratch requires a dedicated stream")
        if bound is None:
            if torch.cuda.is_current_stream_capturing():
                raise ColdCapture("warm up paged TopK before capture")
            with self._bind_lock:
                if self._stream is not None and self._stream != stream:
                    raise ValueError("TopK scratch requires a dedicated stream")
                bound = self._cache.get(p)
                if bound is None:
                    bound = build(p, (scores, lengths, page_table), self._max_split, *self._mask)
                    if bound is None:
                        raise PolyUnsupported("unsupported paged TopK")
                    launcher, scratch = bound
                    bound = launcher, scratch, _signature(scratch[0]) if scratch else None
                    self._stream = stream
                    self._cache[p] = bound
        launcher, scratch, workspace_sig = bound
        if scratch:
            workspace, = scratch
            if _signature(workspace) != workspace_sig:
                raise ValueError("TopK scratch changed after binding")
            lo = workspace_sig[-1]
            hi = lo + workspace.nbytes
            # The three validated inputs all use four-byte elements.
            spans = ((p.rows - 1) * p.score_stride + p.width, p.rows,
                     (p.rows - 1) * p.table_stride + page_table.size(1))
            for value, span in zip(inputs, spans):
                start = value[-1]
                if start < hi and lo < start + span * 4:
                    raise ValueError("TopK inputs overlap cluster scratch")
        return launcher, scratch, scores, lengths, page_table, (stream, inputs, workspace_sig)

    @staticmethod
    def launch(launcher, scratch, scores, lengths, page_table, guard):
        _, inputs, workspace_sig = guard
        if ((_signature(scores), _signature(lengths), _signature(page_table)) != inputs
                or len(scratch) != int(workspace_sig is not None)
                or (scratch and _signature(scratch[0]) != workspace_sig)):
            raise ValueError("TopK buffers changed after binding")
        return TopkPaged._launch(launcher, scratch, scores, lengths, page_table, guard)

    @staticmethod
    def _launch(launcher, scratch, scores, lengths, page_table, guard):
        if TopkPaged._current_stream() != guard[0]:
            raise ValueError("TopK launch must use the binding stream")
        out = lengths.new_empty((scores.size(0), 2048))
        launcher([scores, lengths, page_table, out, *scratch])
        return out

    def run(self, scores, lengths, page_table, *, library):
        """Delegate unsupported widths including the init/local mask to the caller."""
        width = scores.size(1)
        if not 0 < width <= 131392 or width % 4:
            return library(scores, lengths, page_table, *self._mask)
        try:
            bound = self.bind(scores, lengths, page_table)
        except (ColdCapture, PolyUnsupported):
            return library(scores, lengths, page_table, *self._mask)
        return self._launch(*bound)


class TopkSplit(TopkPaged):
    """Always launch one cluster per row, including for narrow score buffers."""

    def __init__(self, num_init=0, num_local=0, *, max_split=16):
        super().__init__(num_init, num_local)
        if type(max_split) is not int or max_split not in (4, 8, 16):
            raise ValueError("expected 4, 8 or 16 CTAs")
        self._max_split = max_split
