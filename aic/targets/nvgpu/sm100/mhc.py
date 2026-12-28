"""Bind the cluster kernel without touching any rank's counters or slots."""
from threading import Lock

import torch

from aic.targets.nvgpu.runtime import Launcher, PtxModule, kernels_ptx
from aic.core.codegen.nvgpu.sm100.mhc.ar import emit_mhc, emit_step_2a, f32_bits
from aic.problems.mhc.ar import MhcProblem
from aic.core.codegen.nvgpu.sm100.mhc.lowering import lower_mhc
from aic.core.implementations import implementations
from aic.targets.nvgpu.common.collective import peer_ranges
from aic.targets.nvgpu.common.contracts import match_mhc_ar
from aic.sched.nvgpu.sm100.mhc.ar import CLUSTER, mhc_schedule

__all__ = ["f32_bits", "gen_step_2a", "gen_step_2b"]

_MODULES = {}
_VARIANT_LOCKS = {}
_LAUNCHERS = {}


def gen_step_2a():
    return kernels_ptx(emit_step_2a())


def gen_step_2b(quant=False, pdl=False, sinkhorn=False, comb_logits=False, world=0, maxnreg=0):
    """post-mix, partials, cluster exchange and token scalars; writes residual_out, post_out and the comb logits (halops `return_logits=True`).
    With world > 0 (step 4) the all-reduce of x over `world` ranks is fused (halops `kFuseAR`, the Lamport protocol with 16 byte flags-free slots):
    tensors: counters follows the others; scalars: slot_bytes, tp_rank, num_counters, own (this rank's buffer pointer), peer0 .. peer{world-1} follow the
    others. One token per cluster, so T must not exceed the clusters that fit on the GPU at once (8 for this kernel).
    With comb_logits=True (halops `comb_is_logits`) the input comb holds logits: the 9th warp normalizes them with Sinkhorn into shared memory and the
    post-mix waits for it (named barrier 1 over 288 threads); needs the two extra scalars as well.
    With sinkhorn=True (step 2d) a 9th warp (block 288) normalizes the comb logits with the Sinkhorn iterations while the others finish, writing comb_out
    as halops without `return_logits`; two more scalars follow: sk_eps (f32 bits) and repeat (int).
    With quant=True (step 2c) also RMSNorm and MXFP8: params norm_weight, layer_out, q_out, sf_out follow mix_out; writes layer_out, q and sf.
    Grid (16, T), cluster (16, 1, 1), block 256. Params: x, residual, post, comb, fn, hc_scale, hc_base, residual_out, post_out, mix_out (u64) and
    rms_eps, hc_pre_eps, hc_post_mult, norm_eps (the f32 bit patterns, as `Launcher` scalars)."""
    if type(sinkhorn) is not bool:
        raise ValueError("expected a boolean Sinkhorn option")
    # This standalone entry produces one token-independent kernel, without binding a grid.
    problem = MhcProblem(1, world, comb_logits, not sinkhorn)
    plan = lower_mhc(problem, mhc_schedule(problem), quant=quant, pdl=pdl, max_registers=maxnreg)
    return kernels_ptx(emit_mhc(plan))


@implementations.register("mhc_ar", backend="nvgpu", route="kernel")
def bind_mhc(*, problem, scalars, binding, program=None):
    world = problem.world
    if bool(world) != (binding is not None):
        return None
    rms_eps, pre_eps, sk_eps, post_mult, repeat, norm_eps = scalars
    if type(repeat) is not int or not 1 <= repeat <= 2147483647:
        return None
    sinkhorn = not problem.return_logits
    params = [f32_bits(x) for x in (rms_eps, pre_eps, post_mult, norm_eps)]
    if sinkhorn or problem.comb_logits:
        params.extend((f32_bits(sk_eps), int(repeat)))
    if binding is not None:
        slot_bytes, rank, counters, peers = binding
        if (len(peers) != world or peer_ranges(problem.tokens, *binding) is None
                or counters < CLUSTER * problem.tokens):
            return None
        params.extend((slot_bytes, rank, counters, peers[rank], *peers))

    if program is None:
        return None
    match_mhc_ar(program, problem, scalars)
    schedule = mhc_schedule(problem)
    if schedule is None:
        return None
    plan = lower_mhc(problem, schedule)
    device = torch.cuda.current_device()
    key = device, problem, tuple(params)
    launch = _LAUNCHERS.get(key)
    if launch is not None:
        return launch
    if torch.cuda.is_current_stream_capturing():
        return None
    variant = device, world, problem.comb_logits, sinkhorn
    # Different grids and scalar bindings can share the same PTX module.
    with _VARIANT_LOCKS.setdefault(variant, Lock()):
        launch = _LAUNCHERS.get(key)
        if launch is not None:
            return launch
        if variant not in _MODULES:
            ptx = kernels_ptx(emit_mhc(plan))
            _MODULES[variant] = PtxModule(ptx)
        launch = Launcher(_MODULES[variant], plan.name, plan.grid, plan.block, 0, plan.tensors,
                          scalars=params, nonportable_cluster=True, pdl=plan.pdl)
        _LAUNCHERS[key] = launch
        return launch
