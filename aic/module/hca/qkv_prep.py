"""Single-stream HCA Q quantization and SWA cache writes for short decode batches."""
import torch

from aic.module.runtime import ColdCapture
from .hca_input import bind_rows
from aic.problems.hca.qkv_prep import PAGE_BYTES, QkvPrepProblem, page_bytes  # noqa: F401


class QkvPrep:
    """Caller supplies valid positions and unique in-range cache slots or -1."""

    def __init__(self, hidden=1024, q_eps=1e-6, kv_eps=1e-6, *, page_size=256):
        if type(page_size) is not int or page_size not in (128, 256):
            raise ValueError("unsupported SWA page size")
        self.page_size = page_size
        self.stream = torch.cuda.current_stream()
        if torch.cuda.get_device_capability() != (10, 0):
            raise ValueError("SM100 required")
        self.hidden = hidden
        self.eps = float(q_eps), float(kv_eps)
        self.cache = {}

    def warmup(self, tokens, stride):
        if torch.cuda.current_stream() != self.stream:
            raise ValueError("wrong QKV stream")
        key = tokens, self.hidden, stride, self.page_size
        launch = self.cache.get(key)
        if launch is None:
            if torch.cuda.is_current_stream_capturing():
                raise ColdCapture("warm up QKV before capture")
            launch = bind_rows("hca_qkv", QkvPrepProblem(*key), self.eps)
            self.cache[key] = launch
        return launch

    def validate(self, x, qw, kw, freqs, positions, loc, cache):
        if torch.cuda.current_stream() != self.stream:
            raise ValueError("wrong QKV stream")
        self._validate_inputs(x, qw, kw, freqs, positions, loc, cache)

    def _validate_inputs(self, x, qw, kw, freqs, positions, loc, cache):
        if (x.ndim != 2 or x.shape[1] < 1536 or x.stride(1) != 1 or x.stride(0) < x.shape[1]
                or freqs.ndim != 2 or not freqs.shape[0] or cache.ndim != 2 or not cache.shape[0]):
            raise ValueError("invalid QKV layout")
        t = x.shape[0]
        start = cache.data_ptr()
        end = start + cache.numel()
        for a, dtype, shape in ((x, torch.bfloat16, x.shape), (qw, torch.bfloat16, (1024,)),
                                (kw, torch.bfloat16, (512,)), (freqs, torch.float32, (len(freqs), 64)),
                                (positions, torch.int64, (t,)), (loc, torch.int32, (t,)),
                                (cache, torch.uint8, (len(cache), page_bytes(self.page_size.bit_length() - 1)))):
            if (a.device != self.stream.device or a.dtype != dtype or a.shape != shape or a.is_neg()
                    or (a is not x and not a.is_contiguous())):
                raise ValueError("invalid QKV operand")
            ptr = start if a is cache else a.data_ptr()
            if ptr % 16:
                raise ValueError("invalid QKV operand")
            size = ((t - 1) * x.stride(0) + x.shape[1]) if a is x else a.numel()
            if a is not cache and ptr < end and start < ptr + size * a.element_size():
                raise ValueError("cache overlaps QKV inputs")

    def __call__(self, x, qw, kw, freqs, positions, loc, cache):
        args = x, qw, kw, freqs, positions, loc, cache
        return self._run(self._bind(*args), *args)

    def _bind(self, x, qw, kw, freqs, positions, loc, cache):
        self._validate_inputs(x, qw, kw, freqs, positions, loc, cache)
        return self.warmup(x.shape[0], x.stride(0))

    def _run(self, launch, x, qw, kw, freqs, positions, loc, cache):
        t = x.shape[0]
        q = torch.empty((t, self.hidden), dtype=torch.float8_e4m3fn, device=x.device)
        sf = torch.empty((t, self.hidden // 32), dtype=torch.uint8, device=x.device)
        launch([x, qw, q, sf, kw, freqs, positions, loc, cache])
        return q, sf
