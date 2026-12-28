"""SM100 step metadata. Warm each specialization before CUDA graph capture."""
import os
from collections.abc import Callable
from dataclasses import dataclass
from itertools import count
from threading import Lock

import torch

from aic.core.implementations import implementations
from aic.targets.nvgpu.sm100.mla.metadata_binding import bind_metadata  # noqa: F401
from aic.problems.mla.meta import MetaProblem
from aic.targets.nvgpu.common.cache import cache_problem
from aic.core.errors import PolyUnsupported


def check(x, device, rank=1):
    if (not isinstance(x, torch.Tensor) or x.device != device or x.dtype != torch.int32
            or x.layout != torch.strided or x.is_neg() or x.ndim != rank or x.stride(-1) != 1
            or (x.numel() and (not x.data_ptr() or x.data_ptr() % 4))):
        raise ValueError("expected current-device int32 metadata with contiguous last axis")


@dataclass(slots=True)
class _LaunchEntry:
    launch: Callable
    last_used: int


class _Metadata:
    def __init__(self):
        self.modules = {}
        self.launchers = {}
        self._access = count()
        self._bind_lock = Lock()

    def _launcher(self, device, role, geometry, scalars):
        regions = os.getenv("AIC_COMPUTE_REGIONS") == "1"
        key = device, role, geometry, scalars, regions
        entry = self.launchers.get(key)
        if entry is not None:
            entry.last_used = next(self._access)
            return entry.launch
        if torch.cuda.get_device_capability(device) != (10, 0):
            raise ValueError("metadata requires SM100")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("warm metadata before capture")

        # Only a local miss needs the shared MLIR cache. Its eviction must
        # never force a warmed launcher to import a graph during capture.
        with self._bind_lock:
            entry = self.launchers.get(key)
            if entry is not None:
                entry.last_used = next(self._access)
                return entry.launch
            if role == "expand":
                problem, _ = cache_problem(role, geometry, regions=regions)
                variant = ()
            else:
                problem = cache_problem(role, MetaProblem(*geometry), regions=regions)
                variant = problem.window, problem.page, role != "paged", role == "ragged"
            bound = implementations.bind("mla_metadata", backend="nvgpu", route="kernel", exact=True,
                                         problem=problem, variant=variant, device=device,
                                         modules=self.modules, scalars=scalars)
            if bound is None:
                raise PolyUnsupported("no MLA metadata implementation")
            if len(self.launchers) >= 128:
                oldest = min(self.launchers, key=lambda k: self.launchers[k].last_used)
                del self.launchers[oldest]
            self.launchers[key] = _LaunchEntry(bound, next(self._access))
            return bound


class WindowRows(_Metadata):
    def __init__(self, window, page_size):
        super().__init__()
        self.window = window
        self.page = page_size

    def __call__(self, num_rows, seq_lens, page_table, page_rows=None, ragged=False):
        device = torch.device("cuda", torch.cuda.current_device())
        check(seq_lens, device)
        check(page_table, device, 2)
        n = seq_lens.numel()
        if type(ragged) is not bool or (ragged and page_rows is None):
            raise ValueError("ragged windows require offsets")
        if page_rows is not None:
            check(page_rows, device)
            if page_rows.numel() < n:
                raise ValueError("missing row mappings")
        if any(type(v) is not int or not 0 <= v < 2**31 for v in (num_rows, self.window, self.page)):
            raise ValueError("invalid window dimensions")
        role = "ragged" if ragged else "mapped" if page_rows is not None else "paged"
        geometry = num_rows, n, self.window, self.page
        scalars = num_rows, n, *page_table.shape, page_table.stride(0)
        launch = self._launcher(device, role, geometry, scalars)
        outputs = (seq_lens.new_empty(num_rows, self.window), seq_lens.new_empty(num_rows), seq_lens.new_empty(n))
        mapping = seq_lens if page_rows is None else page_rows
        launch((seq_lens, page_table, mapping, *outputs))
        return outputs


class SeqlensExpand(_Metadata):
    """Nonnegative extensions must sum to at most total_len. The suffix is undefined."""

    def __call__(self, extend_seq_lens, seq_lens, total_len):
        device = torch.device("cuda", torch.cuda.current_device())
        check(extend_seq_lens, device)
        check(seq_lens, device)
        if (seq_lens.shape != extend_seq_lens.shape or type(total_len) is not int
                or not 0 <= total_len < 2**31 - 32):
            raise ValueError("invalid expansion geometry")
        n = seq_lens.numel()
        if not n or not total_len:
            return seq_lens.new_empty(total_len)
        launch = self._launcher(device, "expand", (n, total_len), (total_len,))
        out = seq_lens.new_empty(total_len)
        launch((extend_seq_lens, seq_lens, out))
        return out
