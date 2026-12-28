"""Bind the TP4 push protocol without issuing any collective."""
from aic.targets.nvgpu.runtime import Launcher, load_kernels
from aic.core.codegen.nvgpu.sm100.communication.agpush import gen_agpush_kernel
from aic.core.codegen.nvgpu.sm100.communication.bcast import gen_bcast_kernel
from aic.core.implementations import implementations
from aic.targets.nvgpu.common.collective import check_push
from aic.core.codegen.nvgpu.sm100.communication.lowering import lower_agpush


@implementations.register("mla_topk_bcast", backend="nvgpu", route="kernel")
def broadcast_indices(*, problem, counters, slot_bytes, rank):
    if type(rank) is not int or not 0 <= rank < problem.world:
        raise ValueError("invalid push rank")
    check_push(problem, broadcast=True)
    plan = lower_agpush(problem, counters=counters, slot_bytes=slot_bytes, broadcast=True)
    name, text = gen_bcast_kernel(plan)
    return Launcher(load_kernels(text), name, (plan.blocks, 1, 1), (plan.threads, 1, 1),
                    0, 7, pdl=plan.pdl, scalars=(rank, slot_bytes))


@implementations.register("mla_ag_push", backend="nvgpu", route="kernel")
def gather_heads(*, problem, counters, slot_bytes, rank, pdl, specialize):
    if type(rank) is not int or not 0 <= rank < problem.world:
        raise ValueError("invalid push rank")
    check_push(problem, broadcast=False)
    plan = lower_agpush(problem, counters=counters, slot_bytes=slot_bytes, pdl=pdl, specialize=specialize)
    name, text = gen_agpush_kernel(plan, local_rank=rank)
    return Launcher(load_kernels(text), name, (plan.blocks, 1, 1), (plan.threads, 1, 1),
                    0, 8, pdl=plan.pdl, scalars=(rank, slot_bytes))
