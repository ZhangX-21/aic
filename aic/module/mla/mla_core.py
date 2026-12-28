"""Two-grid or persistent MLA local attention. Keep each instance on a single stream."""
import os

import torch

from .mla_decode import BIND_DECLINED, ColdCapture
from aic.core.errors import PolyUnsupported
from aic.core.implementations import implementations
from aic.targets.nvgpu.linalg import read_linalg
from aic.targets.nvgpu.sm100.mla_core import bind_partial, bind_core  # noqa: F401
from aic.importer.mla.partial import import_mla_partial
from .mla_combine import CombineLocal
from aic.problems.mla.core import MlaCoreProblem
from aic.sched.nvgpu.sm100.mla.core import validate_core_tiles


def _validate(inputs, device):
    for x, shape, dtype, alignment in inputs:
        if (not isinstance(x, torch.Tensor) or x.device != device or x.dtype != dtype or x.layout != torch.strided
                or x.is_neg() or x.shape != shape or not x.is_contiguous()
                or not x.data_ptr() or x.data_ptr() % alignment):
            raise ValueError("invalid MLA Core tensor")


def _problem(qn, qr, kv, topk, tl, win, wl, scale, device):
    if not all(isinstance(t, torch.Tensor) for t in (qn, topk, win, kv)):
        raise ValueError("expected MLA tensors")
    if qn.ndim != 3 or any(t.ndim != 2 for t in (topk, win, kv)):
        raise ValueError("invalid MLA Core ranks")
    if type(scale) is not float or not 0 < scale <= 1:
        raise ValueError("invalid attention scale")
    bs = qn.size(0)
    p = MlaCoreProblem(bs, kv.size(0), topk.size(1), win.size(1), scale)
    # Keep validated operands in the shared Partial and persistent kernel order.
    inputs = [
        (kv, (p.rows, 656), torch.uint8, 16),
        (topk, (bs, p.topk), torch.int32, 4), (win, (bs, p.window), torch.int32, 4),
        (tl, (bs,), torch.int32, 4), (wl, (bs,), torch.int32, 4),
        (qn, (bs, 16, 512), torch.bfloat16, 16), (qr, (bs, 16, 64), torch.bfloat16, 16),
    ]
    _validate(inputs, device)
    return p, [x for x, *_ in inputs]


def _bind(problem, *, blocks=None):
    core = blocks is not None
    source = import_mla_partial(problem, core=core, regions=os.getenv("AIC_COMPUTE_REGIONS") == "1")
    options = {"blocks": blocks} if core else {}
    bound = implementations.bind("mla_core" if core else "mla_partial", backend="nvgpu", route="kernel",
                                 exact=True, program=read_linalg(source), problem=problem, **options)
    if bound is None:
        raise PolyUnsupported("unsupported MLA core" if core else "unsupported MLA partial")
    return bound


def _buffers(plan, device):
    mx = torch.empty(plan.problem.batch, plan.tiles, 16, device=device, dtype=torch.float32)
    return mx.new_empty(*mx.shape, 512), mx, torch.empty_like(mx)


class MlaPartial:
    """Return FP32 partial values, maxima, sums and the number of tiles."""

    def __init__(self):
        self.stream = torch.cuda.current_stream()
        if torch.cuda.get_device_capability() != (10, 0):
            raise ValueError("MLA Partial requires SM100")
        self.cache = {}

    def __call__(self, qn, qr, kv, topk, tl, win, wl, scale):
        return self._run(*self._bind(qn, qr, kv, topk, tl, win, wl, scale))

    def try_partial(self, *args):
        """Return None only when preflight declines the model call."""
        try:
            bound = self._bind(*args)
        except BIND_DECLINED:
            return None
        return self._run(*bound)

    def _bind(self, qn, qr, kv, topk, tl, win, wl, scale):
        if torch.cuda.current_stream() != self.stream:
            raise ValueError("wrong MLA Partial stream")
        problem, inputs = _problem(qn, qr, kv, topk, tl, win, wl, scale, self.stream.device)
        return self._prepare(problem, inputs)

    def _prepare(self, problem, inputs):
        if problem not in self.cache:
            if torch.cuda.is_current_stream_capturing():
                raise ColdCapture("warm up MLA Partial before capture")
            self.cache[problem] = _bind(problem)
        plan, kernel = self.cache[problem]
        return plan, kernel, inputs

    def _run(self, plan, kernel, inputs):
        partial, mx, sums = _buffers(plan, self.stream.device)
        kernel([*inputs, partial, mx, sums])
        return partial, mx, sums, plan.tiles


class MlaCore:
    def __init__(self, nprog=None):
        self.stream = torch.cuda.current_stream()
        if torch.cuda.get_device_capability() != (10, 0):
            raise ValueError("MLA Core requires SM100")
        self._nprog = nprog
        self._plans = {}
        self.cache = {}
        self.partial = MlaPartial() if nprog is None else None
        self.combine = CombineLocal() if nprog is None else None

    @property
    def nprog(self):
        return self._nprog

    def __call__(self, qn, qr, kv, topk, tl, win, wl, scale, sink):
        if torch.cuda.current_stream() != self.stream:
            raise ValueError("wrong MLA Core stream")
        p, inputs = _problem(qn, qr, kv, topk, tl, win, wl, scale, self.stream.device)
        bs = p.batch
        sink_spec = (sink, (16,), torch.float32, 16)
        _validate([sink_spec], self.stream.device)
        if self.partial is not None:
            validate_core_tiles(p)
            partial, mx, sums, tiles = self.partial._run(*self.partial._prepare(p, inputs))
            out = self.combine(partial, mx, sums, sink, tiles)
            return partial, mx, sums, tiles, out

        if p not in self._plans:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("warm up MLA Core before capture")
            plan, kernel = _bind(p, blocks=self.nprog)
            self.cache[plan] = kernel, tl.new_zeros(bs + 2)
            self._plans[p] = plan
        plan = self._plans[p]
        kernel, counters = self.cache[plan]
        lo = counters.data_ptr()
        hi = lo + counters.nbytes
        for x in (*inputs, sink):
            if x.data_ptr() < hi and lo < x.data_ptr() + x.nbytes:
                raise ValueError("MLA Core input overlaps counters")
        partial, mx, sums = _buffers(plan, self.stream.device)
        out = torch.empty_like(qn)
        kernel([*inputs, partial, mx, sums, sink, out, counters])
        return partial, mx, sums, plan.tiles, out
