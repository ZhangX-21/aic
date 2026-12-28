"""Bind a verified local VC projection to the ordered TP4 gather."""
from aic.targets.nvgpu.runtime import Launcher, load_kernels
from aic.core.codegen.nvgpu.sm100.mla.vc_ag import gen_vcag_kernel
from aic.core.implementations import implementations
from aic.targets.nvgpu.common.contracts import match_bmm
from aic.core.codegen.nvgpu.sm100.mla.bmm_lowering import lower_vc_ag


@implementations.register("mla_vc_ag", backend="nvgpu", route="kernel")
def bind_vc_ag(*, program, world, rank, blocks, slot_bytes, nc):
    problem, stride = match_bmm(program)
    plan = lower_vc_ag(problem.tokens, world, blocks, slot_bytes, nc)
    if problem != plan.vc.problem or stride != plan.vc.output_stride or not 0 <= rank < world:
        raise ValueError("invalid VC gather layout or rank")
    name, text, smem = gen_vcag_kernel(plan)
    return Launcher(load_kernels(text), name, (plan.push.blocks, 1, 1), plan.vc.block, smem, 9,
                    scalars=(rank, slot_bytes), pdl=plan.push.pdl)
