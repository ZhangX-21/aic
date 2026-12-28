"""Bind the matched BF16 indexer projection to its SM100 kernel."""
from aic.targets.nvgpu.runtime import Launcher, load_kernels
from aic.core.codegen.nvgpu.sm100.projection.wk_proj import gen_wk_kernel
from aic.core.implementations import implementations
from aic.problems.mla.wk_proj import WkProblem
from aic.core.codegen.nvgpu.sm100.projection.lowering import lower_wk_proj


@implementations.register("wk_proj", backend="nvgpu", route="kernel")
def bind_wk_proj(*, problem, stages):
    if not isinstance(problem, WkProblem):
        return None
    plan = lower_wk_proj(problem, stages)
    name, text = gen_wk_kernel(plan)
    return Launcher(load_kernels(text), name, plan.grid, plan.block, plan.smem, 3, pdl=True)
