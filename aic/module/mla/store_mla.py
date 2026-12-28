"""Standalone and direct MLA cache writes for pre-normalized, rotated keys."""
import os
from functools import lru_cache
from threading import Lock

import torch

from aic.core.implementations import implementations
from aic.targets.nvgpu.sm100.mla.store_binding import bind_store  # noqa: F401
from aic.problems.mla.store import StoreProblem
from aic.targets.nvgpu.common.cache import cache_problem
from aic.core.errors import PolyUnsupported
from aic.module.runtime import ColdCapture


def _signature(t):
    if not isinstance(t, torch.Tensor) or t.layout is not torch.strided or t.is_neg():
        raise ValueError("invalid MLA store operand")
    return (t.shape, t.stride(), t.dtype, t.device, t.data_ptr(),
            t.storage_offset(), t.untyped_storage().nbytes())


def _check(sig, device, dtypes, alignment):
    shape, stride, dtype, dev, ptr, offset, capacity = sig
    if dev != device or dtype not in dtypes or not ptr or ptr % alignment:
        raise ValueError("expected aligned input on the current CUDA device")
    # The caller has checked the inner stride. Single-row views may have padding.
    span = (shape[0] - 1) * stride[0] + (shape[1] if len(shape) == 2 else 1)
    size = dtype.itemsize
    if (offset + span) * size > capacity:
        raise ValueError("MLA store operand exceeds its storage")
    return ptr, ptr + span * size


class _Store:
    def __init__(self):
        self.cache = {}
        self.modules = {}
        self._bind_lock = Lock()

    def _bind(self, x, rope, dst=None, loc=None, *, packed=False):
        """Validate for immediate use by _run within the same call."""
        xs, rs = _signature(x), _signature(rope)
        device = xs[3]
        if device.type != "cuda" or device.index != torch._C._cuda_getDevice():
            raise ValueError("expected inputs on the current CUDA device")
        separate = dst is None and loc is None and not packed
        ds, ls = (None, None) if separate else (_signature(dst), _signature(loc))
        guard = xs, rs, ds, ls
        role = "scatter" if packed else "quant" if separate else "store"
        regions = os.getenv("AIC_COMPUTE_REGIONS") == "1"
        layout = self._validated_layout(guard, role)
        # Keep every StoreProblem field and import mode in the key. Only a miss needs MLIR.
        key = device, role, layout, regions
        launch = self.cache.get(key)
        if launch is None:
            if torch.cuda.get_device_capability(device) != (10, 0):
                raise ValueError("requires SM100")
            if torch.cuda.is_current_stream_capturing():
                raise ColdCapture("warm each MLA store layout before capture")
            # Different grids can share a module. Serialize only cold binding.
            with self._bind_lock:
                launch = self.cache.get(key)
                if launch is None:
                    problem = cache_problem(role, StoreProblem(*layout))
                    kind = "mla_setkv" if packed else "mla_kquant" if separate else "mla_cache_store"
                    launch = implementations.bind(kind, backend="nvgpu", route="kernel", exact=True,
                                                  problem=problem, device=device, modules=self.modules)
                    if launch is None:
                        raise PolyUnsupported(f"no implementation for {kind}")
                    self.cache[key] = launch
        return launch, x, rope, dst, loc

    @staticmethod
    @lru_cache(maxsize=128)
    def _validated_layout(guard, role):
        """Memoize only checks derived from immutable metadata, never tensors or launchers."""
        xs, rs, ds, ls = guard
        device = xs[3]
        packed, separate = role == "scatter", role == "quant"
        x_shape, rope_shape, rope_stride = xs[0], rs[0], rs[1]
        if (len(x_shape) != 2 or x_shape[1] != (528 if packed else 512)
                or xs[1][1] != 1 or (x_shape[0] > 1 and xs[1][0] != x_shape[1])):
            raise ValueError("expected dense latent rows")
        m = x_shape[0]
        if (rope_shape != (m, 128 if packed else 64) or rope_stride[1] != 1
                or (packed and m > 1 and rope_stride[0] != 128)):
            raise ValueError("invalid rotary rows")
        if packed:
            x_span = _check(xs, device, (torch.uint8,), 16)
            rope_span = _check(rs, device, (torch.uint8,), 16)
        else:
            x_span = _check(xs, device, (torch.bfloat16,), 8)
            rope_span = _check(rs, device, (torch.bfloat16,), 4)

        cache_stride, loc64 = 656, False
        if not separate:
            dst_shape, dst_stride, loc_dtype = ds[0], ds[1], ls[2]
            if (len(dst_shape) != 2 or dst_shape[1] != 656 or dst_stride[1] != 1
                    or not dst_shape[0] or ls[0] != (m,) or (m > 1 and ls[1][0] != 1)):
                raise ValueError("expected cache rows and one aligned index per token")
            cache_stride, loc64 = dst_stride[0], loc_dtype == torch.int64
            left, right = _check(ds, device, (torch.uint8,), 16)
            loc_span = _check(ls, device, (torch.int32, torch.int64), 8 if loc64 else 4)
            for start, end in (x_span, rope_span, loc_span):
                if left < end and start < right:
                    raise ValueError("cache overlaps a source")

        return m, 64 if packed else rope_stride[0], cache_stride, loc64

    @staticmethod
    def _run(launch, x, rope, dst, loc):
        separate = dst is None
        if separate:
            m = x.size(0)
            dst = torch.empty((m, 528), dtype=torch.uint8, device=x.device)
            loc = torch.empty((m, 128), dtype=torch.uint8, device=x.device)
        launch([x, rope, dst, loc])
        return (dst, loc) if separate else dst


class KQuantSeparate(_Store):
    def try_quant(self, k_nope, k_rope):
        try:
            bound = self._bind(k_nope, k_rope)
        except (ColdCapture, ValueError, PolyUnsupported):
            return None
        return self._run(*bound)

    def __call__(self, k_nope, k_rope):
        return self._run(*self._bind(k_nope, k_rope))


class SetMlaKvBuffer(_Store):
    def try_scatter(self, kv_buffer, loc, nope_part, rope_part):
        try:
            bound = self._bind(nope_part, rope_part, kv_buffer, loc, packed=True)
        except (ColdCapture, PolyUnsupported):
            return False
        self._run(*bound)
        return True

    def __call__(self, kv_buffer, loc, nope_part, rope_part):
        self._run(*self._bind(nope_part, rope_part, kv_buffer, loc, packed=True))


class StoreMla(_Store):
    """Write distinct, valid slots. Zero indices skip the write."""

    def __call__(self, nope, rope, dst, loc):
        if dst is None:
            raise ValueError("missing cache")
        return self._run(*self._bind(nope, rope, dst, loc))
