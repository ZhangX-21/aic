"""Bind standalone MLA cache kernels, sharing device code across launch grids."""
from aic.targets.nvgpu.runtime import Launcher, load_kernels
from aic.core.codegen.nvgpu.sm100.mla.meta import emit_expand, emit_window
from aic.core.codegen.nvgpu.sm100.mla.cache_lowering import lower_expand, lower_meta
from aic.core.implementations import implementations


@implementations.register("mla_metadata", backend="nvgpu", route="kernel")
def bind_metadata(*, problem, variant, device, modules, scalars):
    if type(variant) is not tuple or any(type(v) is not int or not 0 <= v < 2**31 for v in scalars):
        raise ValueError("invalid metadata specialization or scalar arguments")
    if variant:
        if (len(variant) != 4 or any(type(v) is not int for v in variant[:2])
                or variant[:2] != (problem.window, problem.page)
                or len(scalars) != 5 or tuple(scalars[:2]) != (problem.rows, problem.lengths)):
            raise ValueError("metadata arguments disagree with the window problem")
        plan = lower_meta(problem, mapped=variant[2], ragged=variant[3])
    else:
        plan = lower_expand(problem)
        if len(scalars) != 1 or scalars[0] >= 2**31 - 32:
            raise ValueError("invalid metadata expansion capacity")
    key = device, plan.variant, plan.threads
    if plan.variant:
        name, count = "mla_window_rows", 6
        if key not in modules:
            modules[key] = load_kernels(emit_window(plan))
    else:
        name, count = "mla_seqlens_expand", 3
        if key not in modules:
            modules[key] = load_kernels(emit_expand(plan))
    return Launcher(modules[key], name, (plan.blocks, 1, 1), (plan.threads, 1, 1), 0, count, scalars)
