"""Bind the peer sum without issuing communication or changing its epoch."""
from dataclasses import dataclass

from aic.targets.nvgpu.runtime import Launcher, load_kernels
from aic.core.codegen.nvgpu.sm100.communication.oneshot_ar import emit_oneshot
from aic.core.implementations import implementations
from aic.targets.nvgpu.common.collective import check_oneshot, check_peer_addresses
from aic.core.codegen.nvgpu.sm100.communication.lowering import OneShotPlan, lower_oneshot, validate_oneshot


@dataclass(frozen=True)
class OneShotKernel:
    plan: OneShotPlan
    module: object
    launch: Launcher

    def __call__(self, args):
        self.launch(args)


@implementations.register("oneshot_ar", backend="nvgpu", route="kernel")
def bind_oneshot(*, problem, capacity, targets, local):
    # Reject unsupported fan-in before the importer allocates one operand per rank.
    validate_oneshot(problem, capacity)
    check_oneshot(problem)
    plan = lower_oneshot(problem, capacity)
    check_peer_addresses(problem.world, plan.slot_bytes, (*targets, local))
    name, text, grid, block = emit_oneshot(plan)
    module = load_kernels(text)
    launch = Launcher(module, name, grid, block, 0, 3, scalars=(*targets, local), pdl=True)
    return OneShotKernel(plan, module, launch)
