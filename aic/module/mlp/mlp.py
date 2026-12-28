"""Opt-in single-device and tensor-parallel MLP dispatch for the SGLang FX node."""

import torch

from .dense_mlp import DenseMLP, DenseMLPTP4
from .projection import DownWorkspace
from aic.core.errors import PolyUnsupported


_SINGLE_DEVICE = {}  # (device, rows, activation math) -> DenseMLP, independent of layer weights
_module_resolver = None
_tp4_resolver = None
_tp4_vote = None
_tp4_group = None


def set_mlp_tp4_resolver(resolver, *, group=None):
    """Resolve (layer, rows) to a prebuilt DenseMLPTP4 or None.

    Install before capture. With a group, agree on admission using the existing
    same-host vote. Without one the caller guarantees identical eligibility.
    Ranks must enter in order and retain resources through graph destruction.
    No rendezvous or workspace allocation is allowed in this lookup.
    """
    global _tp4_resolver, _tp4_vote, _tp4_group
    if resolver is not None and not callable(resolver):
        raise TypeError("Expected a TP4 plan lookup or None")
    vote = None
    if resolver is not None and group is not None:
        from aic.module.communication.push_vote import group_vote

        if torch.distributed.get_world_size(group) != 4 or torch.cuda.is_current_stream_capturing():
            raise ValueError("install the TP4 resolver collectively before capture")
        vote = group_vote(group, torch.cuda.current_stream().device)
        # Never start a device collective to probe eligibility during capture.
        if vote is None:
            resolver = None
    _tp4_resolver = resolver
    _tp4_vote = vote
    _tp4_group = group if vote is not None else None


def set_mlp_module_resolver(resolver):
    """Install a process-local module ID to layer lookup before warmup, or None to disable."""
    global _module_resolver
    if resolver is not None and not callable(resolver):
        raise TypeError("Expected a layer lookup callable or None")
    _module_resolver = resolver


def _resolve_layer(module_id):
    resolver = _module_resolver
    if resolver is None:
        return None
    try:
        return resolver(module_id)
    except Exception:
        # Only lookup failures are safe to retry through the original op.
        return None


def _bindings(layer):
    """Read current projection plans without retaining the layer or its weights."""
    from sglang.srt.layers.activation import SituAndMul
    from sglang.srt.layers.moe.utils import should_skip_mlp_all_reduce
    from sglang.srt.layers.dp_attention import is_enable_moe_cp_allgather
    from sglang.srt.layers.quantization.ernie55_low_latency_gemm import Ernie5_5LowLatencyGemm as G
    from sglang.srt.runtime_context import get_parallel

    mlp = getattr(layer, "mlp", None)
    gate_up = getattr(getattr(mlp, "gate_up_proj", None), G.PLAN_ATTR, None)
    down = getattr(getattr(mlp, "down_proj", None), G.PLAN_ATTR, None)
    if gate_up is None or down is None or not hasattr(mlp, "act_fn") or getattr(layer, "_dense_replicated", True):
        return None
    tp = get_parallel().tp_size
    if tp not in (1, 4) or should_skip_mlp_all_reduce():
        return None
    if get_parallel().attn_dp_size != 1 or is_enable_moe_cp_allgather():
        return None
    if getattr(mlp.down_proj, "reduce_results", None) is not True or getattr(mlp.down_proj, "parallel_group", None) != "tp":
        return None
    act = mlp.act_fn
    if type(act) is not SituAndMul:
        return None
    if (getattr(act, "beta", None), getattr(act, "linear_beta", None)) != (4.0, 25.0):
        return None
    return tp, (gate_up, down)


def _tp4(layer, args):
    resolver = _tp4_resolver
    if resolver is None:
        return None
    x = args[0]
    try:
        op = resolver(layer, x.shape[0])
    except Exception:
        return None
    if type(op) is not DenseMLPTP4 or op.down.rows != x.shape[0] or op.down.device != x.device:
        return None
    if not op.activation.plan.problem.fast_activation:
        return None
    ws = op.down.workspace
    if not isinstance(ws, DownWorkspace) or ws.stream != torch.cuda.current_stream():
        return None
    if _tp4_group is not None and ws.group is not _tp4_group:
        return None
    for tensor in args:
        start = tensor.data_ptr()
        if any(start < hi and lo < start + tensor.nbytes for lo, hi in ws.reserved):
            return None
    return op, args


def _prepare(layer, x, dep):
    try:
        bindings = _bindings(layer)
    except ImportError:
        return None
    if bindings is None:
        return None
    tp, bindings = bindings
    # In split FFN graphs dep orders the MLP after side-stream Sinkhorn.
    # TP4 substitution changes greedy decode in this graph despite matching
    # isolated projections. Decide before consulting a collective plan and
    # never read the pending tensor. The graph signature is common to all ranks.
    if tp == 4 and dep is not None:
        return None
    for projection in (layer.mlp.gate_up_proj, layer.mlp.down_proj, *bindings):
        if getattr(projection, "bias", None) is not None:
            return None
    args = [x]
    for projection in bindings:
        args.extend((getattr(projection, "weight", None), getattr(projection, "sfb", None)))
    if not DenseMLP.supports(*args):
        return None
    if tp == 4:
        return _tp4(layer, args)
    # Match the actual CUDA variant used by SituAndMul.forward_cuda. A
    # standalone DenseMLP and callers without this contract keep strict math.
    try:
        from sglang.kernels.jit.utils import get_activation_cuda_cflags
    except ImportError:
        fast_activation = False
    else:
        fast_activation = "--use_fast_math" in get_activation_cuda_cflags()
    key = (x.device, x.shape[0], fast_activation)
    if key not in _SINGLE_DEVICE:
        if torch.cuda.is_current_stream_capturing():
            return None
        try:
            _SINGLE_DEVICE[key] = DenseMLP(x.shape[0], fast_activation=fast_activation)
        except PolyUnsupported:
            return None
    return _SINGLE_DEVICE[key], args


def decode_mlp(x, dep, module_id):
    """Resolve every invocation before consulting the shape cache or launching kernels."""
    layer = _resolve_layer(module_id)
    bound = _prepare(layer, x, dep) if layer is not None else None
    if _tp4_vote is not None:
        # Even a missing layer or plan votes before any rank starts GateUp.
        ws_id = bound[0].down.workspace.vote_id if bound and type(bound[0]) is DenseMLPTP4 else 0
        rows = x.size(0) if x.ndim else 0
        if not _tp4_vote.agree((int(bound is not None), ws_id, rows, -1, 0, 0, 0, 0, 0)):
            bound = None
    if bound is not None:
        op, args = bound
        return op(*args)
    return torch.ops.sglang.module_mlp.default(x, dep, module_id)


def aic_module_mlp(x, dep, module_id):
    """Compatibility entry with the same lookup and fallback contract as FX."""
    return decode_mlp(x, dep, module_id)
