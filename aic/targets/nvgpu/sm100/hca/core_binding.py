"""Bind the logical peer exchange to the TP4 push plane and grid tickets."""
from aic.targets.nvgpu.runtime import Launcher, load_kernels
from aic.core.codegen.nvgpu.sm100.hca.core import SMEM_PARTIAL, gen_core_kernel, gen_late_tile
from aic.core.implementations import implementations
from aic.targets.nvgpu.common.hca_core import match_core
from aic.sched.nvgpu.sm100.hca.core import core_schedule
from aic.core.codegen.nvgpu.sm100.hca.lowering import lower_persistent


@implementations.register("hca_core", backend="nvgpu", route="kernel")
def bind_core(*, source, rank, late, regions, slot_bytes, sms):
    problem, blocks = match_core(source, rank=rank, late=late, regions=regions)
    producers = core_schedule(late)
    partial, combine, grid = lower_persistent(problem, blocks, slot_bytes, sms, late, producers)
    producer = None
    if grid:
        name, text = gen_late_tile(partial)
        producer = Launcher(load_kernels(text), name, grid, (128, 1, 1), SMEM_PARTIAL, 13, pdl=True)
    name, text = gen_core_kernel(partial, combine, late_skip=late)
    plan = combine["PLAN"]
    launch = Launcher(load_kernels(text), name, (plan.blocks, 1, 1), (plan.threads, 1, 1),
                      SMEM_PARTIAL, 27 if late else 24, scalars=(rank, slot_bytes), pdl=True)
    if late:
        from aic.targets.nvgpu.cuda import set_smem_carveout

        set_smem_carveout(launch.lib, launch.fn, 100)
    return launch, producer
