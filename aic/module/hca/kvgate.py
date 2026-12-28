from aic.problems.hca.kvgate import KvGateProblem
from aic.sched.nvgpu.sm100.hca.kvgate import validate_kvgate
from aic.core.codegen.nvgpu.sm100.hca.input_lowering import workspace_sizes
from .hca_input import bind


def _overlap(a, b):
    def end(t):
        return t.data_ptr() + ((t.size(0) - 1) * t.stride(0) + (t.size(1) if t.ndim == 2 else 1)) * t.element_size()
    return a.data_ptr() < end(b) and b.data_ptr() < end(a)


class KvGate:
    """Single-stream BF16 projection with ready, immutable weights. Warm up each shape and weight address before capture."""

    def __init__(self, N=1024, K=4096, CB=16, WPC=1, *, weight_capacity=64):
        import torch

        if type(weight_capacity) is not int or weight_capacity < 1:
            raise ValueError("expected a positive weight map capacity")
        self.weight_capacity = weight_capacity
        validate_kvgate(KvGateProblem(1, N, K, K), CB, WPC)
        if torch.cuda.get_device_capability() != (10, 0):
            raise ValueError("KvGate requires SM100")
        self.stream = torch.cuda.current_stream()
        self.WPC = WPC
        self.N = N
        self.K = K
        self.CB = CB
        self.torch = torch
        self.cache = {}
        self.maps = {}
        scratch, counters = workspace_sizes(N)
        self.ws = torch.empty(scratch, dtype=torch.float32, device="cuda")
        self.cnt = torch.zeros(counters, dtype=torch.int32, device="cuda")

    def supports(self, x):
        if (x.device != self.ws.device or x.dtype != self.torch.bfloat16 or x.ndim != 2
                or x.shape[1] != self.K or x.stride(1) != 1 or x.is_neg() or x.data_ptr() % 16):
            return False
        try:
            validate_kvgate(KvGateProblem(x.size(0), self.N, self.K, x.stride(0)), self.CB, self.WPC)
        except ValueError:
            return False
        return True

    def __call__(self, x, w, out=None):
        torch = self.torch
        if torch.cuda.current_stream() != self.stream:
            raise ValueError("use the workspace creation stream")
        if (not self.supports(x) or w.device != x.device or w.shape != (self.N, self.K)
                or w.dtype != x.dtype or not w.is_contiguous() or w.is_neg() or w.data_ptr() % 16):
            raise ValueError("expected aligned BF16 inputs and packed weights")
        T = x.shape[0]
        if out is not None and (out.shape != (T, self.N) or out.dtype != torch.float32
                                or not out.is_contiguous() or out.device != x.device or out.is_neg()
                                or out.data_ptr() % 4 or _overlap(x, out) or _overlap(w, out)):
            raise ValueError("expected separate packed FP32 output")
        if any(_overlap(t, buf) for t in (x, w, out) if t is not None for buf in (self.ws, self.cnt)):
            raise ValueError("workspace alias")
        key = (T, x.stride(0))
        capturing = torch.cuda.is_current_stream_capturing()
        if key not in self.cache:
            if capturing:
                raise RuntimeError("warm up shape and weights before capture")
            self.cache[key] = bind("hca_kvgate", (x, w), (self.CB, self.WPC))
        launch, layout = self.cache[key]
        map_key = (w.data_ptr(), layout)
        if capturing and map_key not in self.maps:
            raise RuntimeError("warm up shape and weights before capture")
        if out is None:
            out = torch.empty(T, self.N, dtype=torch.float32, device=x.device)
        blob = self.maps.get(map_key)
        if blob is None:
            from aic.targets.nvgpu.cuda import encode_tensor_map

            blob = encode_tensor_map(w.data_ptr(), *layout)
            if len(self.maps) >= self.weight_capacity:
                self.maps.pop(next(iter(self.maps)))
            self.maps[map_key] = blob
        launch([w, x, out, self.ws, self.cnt], (blob,))
        return out
