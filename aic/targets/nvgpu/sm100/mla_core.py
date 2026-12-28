"""Bind split attention or its persistent queue after whole-graph verification."""
from aic.targets.nvgpu.runtime import Launcher, load_kernels
from aic.core.codegen.nvgpu.sm100.mla.core import gen_core_kernel, gen_split, SMEM_CORE, SMEM
from aic.core.implementations import implementations
from aic.targets.nvgpu.common.contracts import verify_partial
from aic.core.codegen.nvgpu.sm100.mla.core_lowering import lower_core, lower_partial


def _split(plan):
    name, text = gen_split(plan)
    return Launcher(load_kernels(text), name, plan.grid, plan.block, SMEM, 10, pdl=True)


@implementations.register("mla_partial", backend="nvgpu", route="kernel")
def bind_partial(*, program, problem):
    verify_partial(program, problem, core=False)
    plan = lower_partial(problem)
    return plan, _split(plan)


@implementations.register("mla_core", backend="nvgpu", route="kernel")
def bind_core(*, program, problem, blocks):
    verify_partial(program, problem, core=True)
    if blocks is None:
        raise ValueError("persistent MLA Core requires a block budget")
    plan = lower_core(problem, blocks)
    name, text = gen_core_kernel(plan)
    return plan, Launcher(load_kernels(text), name, plan.grid, plan.block, SMEM_CORE, 13, pdl=True)
