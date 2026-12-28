"""Single-launch MLA KV preparation on SM100."""
import os
from threading import Lock

import torch

from aic.core.implementations import implementations
from aic.targets.nvgpu.sm100.mla.stages import bind_standalone  # noqa: F401
from aic.problems.mla.kvprep import KvPrepProblem
from aic.targets.nvgpu.common.cache import cache_problem
from aic.core.errors import PolyUnsupported


class MlaKvPrep:
    """Supply ready norm weights, valid positions and unique nonzero slots. Zero skips a row."""

    def __init__(self, eps, hid=1024):
        self.eps = float(eps)
        self.hid = hid
        self.cache = {}
        self._bind_lock = Lock()

    def __call__(self, qkv, kv_weight, cos_sin_cache, positions, *, kv_buffer=None, loc=None,
                 nope_part=None, rope_part=None):
        launch, args = self.prepare(qkv, kv_weight, cos_sin_cache, positions, kv_buffer=kv_buffer,
                                    loc=loc, nope_part=nope_part, rope_part=rope_part)
        launch(args)

    def prepare(self, qkv, kv_weight, cos_sin_cache, positions, *, kv_buffer=None, loc=None,
                nope_part=None, rope_part=None):
        """Bind without mutating the cache so the caller can decline safely."""
        device = torch.device("cuda", torch.cuda.current_device())

        def check(x, dtype, alignment, ndim):
            if (not isinstance(x, torch.Tensor) or x.device != device or x.layout != torch.strided
                    or x.dtype not in dtype or x.is_neg() or not x.data_ptr() or x.data_ptr() % alignment
                    or x.ndim != ndim or x.stride(-1) != 1):
                raise ValueError("invalid KV preparation operand")

        check(qkv, (torch.bfloat16,), 32, 2)
        check(kv_weight, (torch.bfloat16,), 32, 1)
        check(cos_sin_cache, (torch.float32,), 16, 2)
        check(positions, (torch.int64,), 8, 1)
        m = qkv.size(0)
        if (kv_weight.shape != (512,) or positions.shape != (m,) or cos_sin_cache.size(1) != 64
                or not cos_sin_cache.is_contiguous()):
            raise ValueError("invalid KV parameters")
        inputs = [qkv, kv_weight, cos_sin_cache, positions]
        parts = nope_part is not None or rope_part is not None
        if parts:
            if kv_buffer is not None or loc is not None:
                raise ValueError("choose either separate outputs or a cache")
            outputs = [nope_part, rope_part]
            for x, width in zip(outputs, (528, 128)):
                check(x, (torch.uint8,), 16, 2)
                if x.shape != (m, width) or not x.is_contiguous():
                    raise ValueError("invalid packed output")
            args = inputs + outputs
        else:
            check(kv_buffer, (torch.uint8,), 16, 2)
            check(loc, (torch.int32, torch.int64), 4, 1)
            if loc.shape != (m,) or loc.data_ptr() % loc.element_size() or kv_buffer.size(1) != 656:
                raise ValueError("invalid cache or slot array")
            args = inputs + [kv_buffer, loc]
            inputs.append(loc)
            outputs = [kv_buffer]
        if type(self.hid) is not int or self.hid < 0 or qkv.size(1) < self.hid + 576:
            raise ValueError("incomplete QKV row")

        def end(x):
            span = x.numel() if x.ndim == 1 else (x.size(0) - 1) * x.stride(0) + x.size(1)
            return x.data_ptr() + x.element_size() * span

        for out in outputs:
            if any(out.data_ptr() < end(x) and x.data_ptr() < end(out) for x in inputs):
                raise ValueError("overlapping KV output")
            inputs.append(out)

        # Only immutable specialization fields go in the key. Addresses and
        # overlap checks belong to this call, even when the launcher is warm.
        layout = (m, qkv.stride(0), self.hid, self.eps, 0 if parts else kv_buffer.stride(0),
                  not parts and loc.dtype == torch.int64, parts)
        regions = os.getenv("AIC_COMPUTE_REGIONS") == "1"
        key = device, torch.cuda.current_stream(), layout, regions
        launch = self.cache.get(key)
        if launch is not None:
            return launch, args
        if torch.cuda.is_current_stream_capturing() or torch.cuda.get_device_capability(device) != (10, 0):
            raise ValueError("warm up on SM100 before graph capture")
        with self._bind_lock:
            launch = self.cache.get(key)
            if launch is None:
                role = "parts" if parts else "prep"
                matched = cache_problem(role, KvPrepProblem(*layout), regions=regions)
                launch = implementations.bind("mla_kvprep_standalone", backend="nvgpu", route="kernel",
                                              exact=True, problem=matched)
                if launch is None:
                    raise PolyUnsupported("no standalone KV preparation implementation")
                self.cache[key] = launch
        return launch, args
