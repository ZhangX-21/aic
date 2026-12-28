"""Direct binding for a complete standalone partial or late update."""
from aic.targets.nvgpu.runtime import Launcher, load_kernels
from aic.core.codegen.nvgpu.sm100.hca.core import SMEM_PARTIAL, gen_late_tile, gen_partial_kernel
from aic.core.implementations import implementations
from aic.targets.nvgpu.common.hca_partial import match_partial
from aic.core.codegen.nvgpu.sm100.hca.lowering import lower_standalone
from aic.sched.nvgpu.sm100.hca.core import partial_schedule


@implementations.register("hca_partial", backend="nvgpu", route="kernel")
def bind_partial(*, source, mode, regions, metadata_ready=False):
    problem = match_partial(source, mode, regions=regions)
    schedule = partial_schedule(mode, tiles=problem.tiles, metadata_ready=metadata_ready)
    cfg, grid = lower_standalone(problem, mode, schedule, metadata_ready=metadata_ready)
    late = mode == 2
    name, text = gen_late_tile(cfg) if late else gen_partial_kernel(cfg)
    # Mode 2 aliases the three logical results and 14-word prefix to their
    # incoming buffers. Only the selected CTA writes, then publishes release.
    return Launcher(load_kernels(text), name, grid, (128, 1, 1), SMEM_PARTIAL,
                    13 if late else 12, pdl=late or cfg["PIPELINE_FIRST"])
