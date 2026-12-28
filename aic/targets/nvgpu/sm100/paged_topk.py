"""Bind verified paged selection and allocate per-stream cluster scratch."""
from contextlib import ExitStack

import torch

from aic.targets.nvgpu.cuda import LaunchConfig, max_active_clusters
from aic.targets.nvgpu.runtime import Launcher, load_kernels
from aic.core.codegen.nvgpu.sm100.mla.paged_cluster import gen_select_kernel
from aic.core.codegen.nvgpu.sm100.mla.paged_topk import gen_topk_kernel
from aic.targets.nvgpu.common.contracts import verify_paged_topk
from aic.core.implementations import implementations
from aic.core.codegen.nvgpu.sm100.mla.topk_lowering import lower_topk, lower_topk_split


def resident(launcher, split, rows, block, smem):
    cfg = LaunchConfig.cluster((split, rows, 1), block, smem, (split, 1, 1))
    return max_active_clusters(launcher.lib, launcher.fn, cfg) >= rows


@implementations.register("paged_topk", backend="nvgpu", route="kernel")
def bind_paged_topk(*, program, problem, device, ni, nl, budget):
    p = problem
    plan = lower_topk(p) if budget is None else lower_topk_split(p, budget)
    verify_paged_topk(program, p, ni, nl)
    cfg = dict(SS=p.score_stride, PTS=p.table_stride, W=p.width, NI=ni, NL=nl)
    if not plan.clusters:
        name, text, smem = gen_topk_kernel(cfg)
        with ExitStack() as cleanup:
            mod = load_kernels(text)
            cleanup.callback(mod.unload)
            launcher = Launcher(mod, name, plan.grid(p.rows, 1), plan.block, smem, 4, pdl=True)
            cleanup.pop_all()
            return launcher, ()
    for cluster in plan.clusters:
        split = cluster.grid[0]
        name, text = gen_select_kernel(dict(cfg, **cluster.options))
        # Only the selected module can be referenced by a launch or graph replay.
        with ExitStack() as cleanup:
            mod = load_kernels(text)
            cleanup.callback(mod.unload)
            launcher = Launcher(mod, name, cluster.grid, plan.block, cluster.smem, 5,
                                nonportable_cluster=split > 8, pdl=cluster.distributed)
            # The smallest cluster can also run in waves.
            if cluster is not plan.clusters[-1] and not resident(launcher, split, p.rows, plan.block, cluster.smem):
                continue
            scratch = torch.zeros((p.rows, cluster.words), dtype=torch.int32, device=device)
            cleanup.pop_all()
            return launcher, (scratch,)
    raise ValueError("empty TopK schedule")
