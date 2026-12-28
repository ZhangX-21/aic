"""Bind inverse rotation, contraction and block quantization as one operation."""
from aic.targets.nvgpu.runtime import Launcher, load_kernels
from aic.core.codegen.nvgpu.sm100.hca.postmix import SMEM_POSTMIX, gen_postmix_kernel
from aic.core.implementations import implementations
from aic.targets.nvgpu.common.hca_postmix import match_postmix
from aic.core.codegen.nvgpu.sm100.hca.lowering import lower_postmix


@implementations.register("hca_postmix", backend="nvgpu", route="kernel")
def bind_postmix(*, source, regions, sms, grid):
    problem = match_postmix(source, regions=regions)
    plan = lower_postmix(problem, sms, grid)
    name, text = gen_postmix_kernel(plan)
    launch = Launcher(load_kernels(text), name, (plan.grid, 1, 1),
                      (128, 1, 1), SMEM_POSTMIX, 6, pdl=True)
    return plan, launch
