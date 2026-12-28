"""Dedicated TP4 head gather on an AIC symmetric push workspace."""
import torch

from aic.core.errors import PolyUnsupported
from aic.core.implementations import implementations
from aic.targets.nvgpu.sm100.mla import push  # noqa: F401
from aic.core.dtypes import bfloat16
from aic.problems.communication.agpush import PushProblem


def _binding_key(ws, key):
    # These values are baked into the launcher, even on a warm graph capture.
    return key, ws.world_size, ws.rank, ws.counter.device, ws.counter.numel(), ws.max_push_size


class AllGatherPush:
    """Use identical input shapes and collective order on all four ranks."""

    def __init__(self, workspace, *, pdl=True, specialize=True):
        self.workspace = workspace
        self.pdl = pdl
        self.specialize = specialize
        self.cache = {}
        self.last = None

    def __call__(self, inp, out):
        ws = self.workspace
        rows, width = inp.shape if inp.ndim == 2 and inp.size(1) in (128, 256) else (0, 0)
        # Reuse only immutable geometry. A peer may have
        # evicted its cache or supplied an invalid buffer since the last call.
        shape = _binding_key(ws, (rows, width, self.pdl, self.specialize))
        if self.last is None or self.last[0] != shape:
            problem = PushProblem(ws.world_size, inp.numel(), bfloat16)
            self.last = shape, problem, (1, problem.elements, width, int(self.pdl), int(self.specialize))
        signature = self.last[2]
        operands = ((inp, (rows, width), torch.bfloat16), (out, (4 * rows, width), torch.bfloat16))
        launch = agree_push(ws, self.cache, shape, signature, self._prepare, operands)
        launch([inp, out, *ws.workspaces, ws.workspaces[ws.rank], ws.counter])

    def _prepare(self):
        return implementations.bind("mla_ag_push", backend="nvgpu", route="kernel", exact=True,
                                    problem=self.last[1], rank=self.workspace.rank,
                                    counters=self.workspace.counter.numel(), slot_bytes=self.workspace.max_push_size,
                                    pdl=self.pdl, specialize=self.specialize)


def valid_payload(tensor, shape, dtype, device):
    """The push kernels read and write contiguous 16-byte vectors."""
    return bool(_payload_address(tensor, shape, dtype, device))


def _payload_address(tensor, shape, dtype, device):
    return (tensor.device == device and tensor.dtype == dtype and tensor.layout == torch.strided
            and tensor.shape == shape and tensor.is_contiguous() and not tensor.is_neg()
            and (ptr := tensor.data_ptr()) % 16 == 0 and ptr)


def _validate(ws, operands):
    # A bad stream must vote no before peers publish any payload.
    if torch.cuda.current_stream() != ws.owner.stream:
        raise ValueError("wrong workspace stream")
    spans = list(ws.reserved)
    device = ws.counter.device
    for tensor, shape, dtype in operands:
        start = _payload_address(tensor, shape, dtype, device)
        if not start:
            raise ValueError("invalid push buffer")
        end = start + tensor.nbytes
        for lo, hi in spans:
            if start < hi and lo < end:
                raise ValueError("overlapping push buffers")
        spans.append((start, end))


def agree_push(ws, cache, key, signature, prepare, operands=()):
    """Agree before every eager launch, even if only one rank lost its cache."""

    failure = None
    if operands:
        try:
            _validate(ws, operands)
        except (ValueError, RuntimeError) as error:
            failure = error
    launch = cache.get(key)
    if torch.cuda.is_current_stream_capturing():
        if failure is not None:
            raise failure
        if launch is None:
            raise RuntimeError("warm up push before graph capture")
        return launch

    vote = getattr(ws, "push_vote", None)
    fields = (ws.push_id, ws.counter.numel(), ws.max_push_size, *signature)
    if vote is None:
        local = torch.tensor((1, *fields), device=ws.counter.device, dtype=torch.int64)
        peers = local.new_empty(ws.world_size * local.numel())
    cold = launch is None
    if failure is None and cold:
        try:
            launch = prepare()
        except Exception as error:
            failure = error
    ready = failure is None and launch is not None
    if vote is not None:
        agreed = vote.agree((int(ready), *fields))
    else:
        if not ready:
            local[0] = 0
        torch.distributed.all_gather_into_tensor(peers, local, group=ws.group)
        agreed = torch.equal(peers.view(ws.world_size, -1), local.expand(ws.world_size, -1))
    if failure is not None:
        raise failure
    if launch is None or not agreed:
        raise PolyUnsupported("TP4 ranks declined or selected different push operations")
    if cold:
        cache[key] = launch
    return launch


def bind_push(ws, problem, kind, *, cache, width, operands=(), **options):
    def prepare():
        return implementations.bind(kind, backend="nvgpu", route="kernel", exact=True,
                                    problem=problem, rank=ws.rank, counters=ws.counter.numel(),
                                    slot_bytes=ws.max_push_size, **options)

    signature = (int(kind == "mla_ag_push"), problem.elements, width,
                 int(options.get("pdl", False)), int(options.get("specialize", False)))
    key = _binding_key(ws, (kind, problem, width, tuple(sorted(options.items()))))
    return agree_push(ws, cache, key, signature, prepare, operands)
