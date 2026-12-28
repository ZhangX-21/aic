"""Lower a complete rounded activation and group quantization."""
from aic.targets.nvgpu.runtime import Launcher, load_kernels
from aic.core.codegen.nvgpu.sm100.mlp.situ_quant import emit_situ_quant, lower_situ_quant
from aic.core.implementations import implementations
from aic.targets.nvgpu.common.contracts import match_situ


@implementations.register("situ_quant", backend="nvgpu", route="kernel")
def bind_situ(*, program, problem):
    plan = lower_situ_quant(match_situ(program, problem))
    module = load_kernels(emit_situ_quant(plan))
    pointers = 4 if plan.problem.return_activation else 3
    launch = Launcher(module, "situ_mxfp8", plan.grid, plan.block, 0, pointers)
    return plan, module, launch
