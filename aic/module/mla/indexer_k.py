"""Independent MLA indexer K cache writer."""
import os

import torch

from aic.backend import compile_fused
from aic.core.errors import LinalgUnsupported
from aic.problems.mla.indexer_k import IndexerKProblem
from aic.sched.nvgpu.sm100.mla.indexer_k import supports_indexer_k
from aic.importer import UnsupportedOp
from aic.importer.mla.decode import indexer_k_prepare, prepare_graph  # noqa: F401
from aic.sched.strategy import CompileMode, compile_mode


class IndexerKStore:
    """Use trusted positions and unique valid slots. Warm on the replay stream."""

    def __init__(self, eps, page_size=64):
        self.eps = float(eps)
        self.page = page_size
        self.cache = {}

    def _compile(self, inputs):
        return compile_fused(prepare_graph(self.eps), inputs, "indexer_k_prepare", page=self.page, policy_scalar=self.eps)

    def try_store(self, key, cache, loc, weight, bias, frequencies, positions):
        """Decline other fused variants. Unsafe addresses still fail in bind."""
        if (key.dtype != torch.bfloat16 or key.ndim != 2 or key.size(0) == 0
                or key.size(1) != 128 or key.stride(1) != 1 or loc.dtype != torch.int64
                or cache.dtype != torch.uint8 or not cache.is_contiguous() or cache.numel() % (132 * self.page)
                or weight.dtype != bias.dtype or weight.dtype != frequencies.dtype
                or weight.dtype != torch.float32 or positions.dtype != torch.int64):
            return False
        args = key, cache.view(-1, 132 * self.page), loc, weight, bias, frequencies, positions
        launch = self.bind(*args)
        if launch is None:
            return False
        launch(args)
        return True

    def bind(self, key, cache, loc, weight, bias, frequencies, positions):
        """Finish all checks before the caller chooses either this launch or the library."""
        device = torch.device("cuda", torch.cuda.current_device())
        if any(not isinstance(x, torch.Tensor) or x.device != device or x.layout != torch.strided or x.is_neg()
               for x in (key, cache, loc, weight, bias, frequencies, positions)):
            raise ValueError("expected strided CUDA tensors on the current device")
        if key.ndim != 2 or key.stride(1) != 1 or cache.ndim != 2 or frequencies.ndim != 2:
            raise ValueError("expected key rows, cache pages and a frequency table")
        m, stride, length = key.size(0), key.stride(0), frequencies.size(0)
        if m <= 0 or length <= 0 or type(self.page) is not int or self.page <= 0:
            raise ValueError("expected nonempty rows, frequency table and positive page size")
        # Both paged writers vector-load each row and narrow the position to int32.
        # An incompatible address must never be passed to the library on a schedule miss.
        if stride < 128 or stride % 4 or length > 2**31:
            raise ValueError("unsupported paged K input layout")
        start = cache.data_ptr()
        end = start + cache.numel()
        if (not start or not cache.numel() or start % 4 or cache.dtype != torch.uint8
                or cache.size(1) != 132 * self.page or not cache.is_contiguous()):
            raise ValueError("invalid indexer cache")
        for x, dtype, shape, align in (
            (key, torch.bfloat16, (m, 128), 8),
            (loc, torch.int64, (m,), 8),
            (weight, torch.float32, (128,), 16),
            (bias, torch.float32, (128,), 16),
            (frequencies, torch.float32, (length, 64), 16),
            (positions, torch.int64, (m,), 8),
        ):
            ptr = x.data_ptr()
            if (not ptr or ptr % align or x.dtype != dtype or x.shape != shape
                    or (x is not key and not x.is_contiguous())):
                raise ValueError("invalid indexer tensor layout")
            if ptr < end:
                span = (m - 1) * stride + 128 if x is key else x.numel()
                if start < ptr + span * x.element_size():
                    raise ValueError("cache overlaps input")
        if (compile_mode() == CompileMode.POLY or os.getenv("AIC_FUSE", "1") != "1"
                or os.getenv("AIC_MLIR_PRE") == "1"):
            return None
        binding = (device, torch.cuda.current_stream(), m, stride, length, self.page, self.eps, os.getenv("AIC_CHIP"),
                   os.getenv("AIC_EB_INDEXER_POLICY"))
        if binding not in self.cache:
            # A known schedule miss can use the original library even during capture.
            if not supports_indexer_k(IndexerKProblem(m, stride, self.page, self.eps)):
                return None
            if torch.cuda.is_current_stream_capturing():
                return None  # The caller still owns the complete fused operation.
            if torch.cuda.get_device_capability() != (10, 0):
                return None
            try:
                self.cache[binding] = self._compile((key, weight, bias, frequencies, positions))
            except (UnsupportedOp, LinalgUnsupported, ImportError):
                return None
        return self.cache[binding]

    def __call__(self, key, cache, loc, weight, bias, frequencies, positions):
        args = key, cache, loc, weight, bias, frequencies, positions
        launch = self.bind(*args)
        if launch is None:
            raise LinalgUnsupported("indexer K requires the AIC compute dialect and a supported Direct plan")
        launch(args)
