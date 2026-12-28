"""Bind a verified local MLA tile reduction."""
from aic.targets.nvgpu.runtime import Launcher, load_kernels
from aic.core.codegen.nvgpu.sm100.mla.combine import gen_combine_local_kernel
from aic.core.implementations import implementations
from aic.problems.mla.combine import MlaCombineProblem
from aic.targets.nvgpu.common.contracts import match_merge
from aic.core.codegen.nvgpu.sm100.mla.core_lowering import lower_combine


@implementations.register("mla_combine", backend="nvgpu", route="kernel")
def bind_local_combine(*, program, problem):
    if MlaCombineProblem(*match_merge(program, direct=True)) != problem:
        return None
    plan = lower_combine(problem)
    name, text, smem = gen_combine_local_kernel(plan)
    return Launcher(load_kernels(text), name, plan.grid, plan.block, smem, 5, pdl=True)
