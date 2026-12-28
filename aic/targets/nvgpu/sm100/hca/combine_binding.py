"""Bind one verified local combine to an ordered push, without launching it."""
from aic.targets.nvgpu.runtime import Launcher, load_kernels
from aic.core.codegen.nvgpu.sm100.hca.combine import gen_combine_kernel
from aic.core.implementations import implementations
from aic.targets.nvgpu.common.contracts import match_combine
from aic.core.codegen.nvgpu.sm100.hca.lowering import lower_combine


@implementations.register("hca_combine", backend="nvgpu", route="kernel")
def bind_combine(*, program, ranks, tpr, ratio, rank, blocks, slot_bytes, specialize):
    p = match_combine(program, ranks, tpr, ratio)
    if not 0 <= rank < ranks:
        raise ValueError("invalid combine rank")
    plan = lower_combine(p, blocks, slot_bytes, specialize)
    cfg = dict(PLAN=plan, NT=p.tiles, T=p.tokens, NL=16, D=512, W=p.ranks,
               C_RATIO=p.ratio, TPR=p.tokens_per_request, NPROG=plan.blocks)
    name, text = gen_combine_kernel(cfg)
    return Launcher(load_kernels(text), name, (plan.blocks, 1, 1), (plan.threads, 1, 1),
                    0, 14, scalars=(rank, slot_bytes), pdl=True)
