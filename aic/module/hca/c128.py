"""Standalone SM100 C128 prefill for trusted SGLang compression plans."""

import torch

from aic.problems.hca.qkv_prep import page_bytes
from aic.core.errors import LinalgUnsupported
from .hca_input import bind_rows
from aic.problems.hca.c128 import C128Problem, NormStoreProblem
from aic.sched.nvgpu.sm100.hca.c128 import validate_norm_store


class UnsupportedBuffer(ValueError):
    """The native launch cannot use this buffer layout."""


def _check_buffer(tensor, shape, dtype=torch.float32):
    device = torch.device("cuda", torch.cuda.current_device())
    if (not isinstance(tensor, torch.Tensor) or tensor.device != device
            or tensor.dtype != dtype or tensor.layout != torch.strided
            or tensor.ndim != len(shape) or not tensor.is_contiguous() or tensor.is_neg()
            or any(n is not None and n != d for n, d in zip(shape, tensor.shape))
            or tensor.data_ptr() % 8):
        raise UnsupportedBuffer(f"Expected aligned contiguous {shape} {dtype} on {device}")


def _bind(kind, problem):
    try:
        return bind_rows(kind, problem)
    except (ValueError, LinalgUnsupported, ImportError) as exc:
        raise UnsupportedBuffer("unsupported HCA computation") from exc


class C128:
    """k = C128(); out = k(kv_buffer [-1, 128, 1024] f32, kv_input [T, 1024] f32, ape [128, 512] f32, plan_c [C, 16] u8, plan_w [W, 8] u8): sglang's
    compress_forward with a CompressorPrefillPlan of ratio 128 (flash_c128_prefill then write_c128_prefill, both PDL), out [C, 512] f32."""

    def __init__(self):
        self.cache = {}

    def cache_key(self, nc, nw):
        return torch.cuda.current_device(), C128Problem(nc, nw)

    def build(self, nc, nw):
        key = self.cache_key(nc, nw)
        if key not in self.cache:
            lc = _bind("hca_compress", key[1]) if nc else None
            lw = _bind("hca_write", key[1]) if nw else None
            self.cache[key] = (lc, lw)
        return self.cache[key]

    def __call__(self, kv_buffer, kv_input, ape, plan_c, plan_w, out=None):
        device = torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.get_device_capability(device) != (10, 0):
            raise UnsupportedBuffer("C128 requires SM100")

        _check_buffer(kv_buffer, (None, 128, 1024))
        _check_buffer(kv_input, (None, 1024))
        _check_buffer(ape, (128, 512))
        _check_buffer(plan_c, (None, 16), torch.uint8)
        _check_buffer(plan_w, (None, 8), torch.uint8)
        nc, nw = len(plan_c), len(plan_w)
        if max(nc, nw) > len(kv_input) or not len(kv_buffer):
            raise UnsupportedBuffer("Invalid plan count or empty state")
        if out is None:
            out = kv_input.new_empty((nc, 512))
        _check_buffer(out, (nc, 512))
        for dst, sources in ((kv_buffer, (kv_input, ape, plan_c, plan_w)),
                             (out, (kv_buffer, kv_input, ape, plan_c, plan_w))):
            for src in sources:
                if max(dst.data_ptr(), src.data_ptr()) < min(dst.data_ptr() + dst.nbytes, src.data_ptr() + src.nbytes):
                    raise UnsupportedBuffer("C128 writable buffers must not overlap")
        compress, write = self.build(nc, nw)
        if compress:
            compress([kv_buffer, kv_input, out, ape, plan_c])
        if write:
            write([kv_buffer, kv_input, plan_w])
        return out


class NormRopeStore:
    """RMSNorm, rotary tail and FP8 cache write for trusted C128 prefill plans."""

    def __init__(self, eps, page_bits):
        self.eps = float(eps)
        self.pb = page_bits
        validate_norm_store(NormStoreProblem(0, 128, page_bits, self.eps))
        self.cache = {}

    def cache_key(self, rows):
        return torch.cuda.current_device(), NormStoreProblem(rows, 128, self.pb, self.eps)

    def build(self, rows):
        key = self.cache_key(rows)
        if not rows:
            return None
        if key not in self.cache:
            self.cache[key] = _bind("hca_store", key[1])
        return self.cache[key]

    def __call__(self, kv, plan_c, weight, freqs, out_loc, kvcache):
        if torch.cuda.get_device_capability() != (10, 0):
            raise UnsupportedBuffer("Expected SM100")
        _check_buffer(kv, (None, 512))
        _check_buffer(plan_c, (len(kv), 16), torch.uint8)
        _check_buffer(weight, (512,))
        _check_buffer(freqs, (None, 64))
        _check_buffer(out_loc, (None,), torch.int64)
        _check_buffer(kvcache, (None, page_bytes(self.pb)), torch.uint8)
        if len(kv) > min(65535, len(out_loc)) or not len(freqs) or not len(kvcache):
            raise UnsupportedBuffer("Invalid prefill dimensions")
        inputs = [kv, plan_c, weight, freqs, out_loc]
        for src in inputs:
            if max(kvcache.data_ptr(), src.data_ptr()) < min(kvcache.data_ptr() + kvcache.nbytes, src.data_ptr() + src.nbytes):
                raise UnsupportedBuffer("Cache overlaps an input")
        if len(kv):
            self.build(len(kv))([*inputs, kvcache])
