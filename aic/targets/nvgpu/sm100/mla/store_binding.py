"""Bind MLA quantization and packed cache writes, sharing device code across launch grids."""
from aic.targets.nvgpu.runtime import Launcher, load_kernels
from aic.core.codegen.nvgpu.sm100.mla.store import emit_quant, emit_scatter
from aic.core.codegen.nvgpu.sm100.mla.cache_lowering import lower_store
from aic.core.implementations import implementations


@implementations.register("mla_cache_store", backend="nvgpu", route="kernel")
def bind_store(*, problem, device, modules):
    return _bind_quant(lower_store(problem), device, modules, fused=True)


@implementations.register("mla_kquant", backend="nvgpu", route="kernel")
def bind_quant(*, problem, device, modules):
    return _bind_quant(lower_store(problem), device, modules, fused=False)


def _bind_quant(plan, device, modules, *, fused):
    text = emit_quant(plan, fused=fused)
    name = "mla_store" if fused else "mla_kquant"
    return _launcher(plan, device, modules, name, text)


@implementations.register("mla_setkv", backend="nvgpu", route="kernel")
def bind_scatter(*, problem, device, modules):
    plan = lower_store(problem, scatter_only=True)
    # With a runtime skip slot, SM100 ptxas can issue PREEXIT before the
    # wide comparison waits for the index load. Slot zero remains reserved.
    scalars = (0,) if plan.problem.loc64 else ()
    return _launcher(plan, device, modules, "mla_setkv", emit_scatter(plan), scalars=scalars)


def _launcher(plan, device, modules, name, text, *, scalars=()):
    key = device, text
    if key not in modules:
        modules[key] = load_kernels(text)
    return Launcher(modules[key], name, plan.grid, plan.block, 0, 4, scalars=scalars, pdl=True)
