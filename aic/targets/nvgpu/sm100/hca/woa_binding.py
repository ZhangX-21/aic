"""Bind four pointer arguments and one by-value TMA descriptor to WoA."""
from aic.core.codegen.nvgpu.common.ptx import tensor_map_param
from aic.targets.nvgpu.runtime import Launcher, load_kernels
from aic.core.codegen.nvgpu.sm100.hca.woa import gen_woa_kernel
from aic.core.implementations import implementations
from aic.targets.nvgpu.common.woa import match_woa
from aic.core.codegen.nvgpu.sm100.hca.woa_lowering import lower_woa
from aic.sched.nvgpu.sm100.hca.woa import woa_schedule


@implementations.register("hca_woa", backend="nvgpu", route="kernel")
def bind_woa(*, source, regions):
    problem = match_woa(source, regions=regions)
    plan = lower_woa(problem, *woa_schedule(problem))
    name, text = gen_woa_kernel(plan)
    module = load_kernels(text, patch=lambda ptx: tensor_map_param(ptx, 4, 128))
    launch = Launcher(module, name, (plan.blocks, 1, 1), (plan.threads, 1, 1),
                      plan.ring.shared, 4, n_blobs=1, pdl=True)
    return plan, module, launch
