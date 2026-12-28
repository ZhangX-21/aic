"""Bind the complete KC or VC contraction on cache misses, before graph capture."""

from aic.targets.nvgpu.runtime import Launcher, load_kernels
from aic.core.codegen.nvgpu.sm100.mla.bmm import emit_bmm
from aic.core.implementations import implementations
from aic.targets.nvgpu.common.contracts import match_postmix, match_bmm
from aic.core.codegen.nvgpu.sm100.mla.bmm_lowering import lower_gathered_postmix, lower_kc, lower_vc


def _bind(program, nc, aligned_x, lower, symbol, table_rows=None):
    problem, stride = match_bmm(program, table_rows=table_rows)
    options = dict(rope=True) if table_rows is not None else {}
    plan = lower(problem, nc, direct_x=True, aligned_x=aligned_x, **options)
    if stride != plan.output_stride:
        raise ValueError(f"unsupported {symbol} destination layout")
    name, text = emit_bmm(plan, symbol)
    return Launcher(load_kernels(text), name, plan.grid, plan.block, plan.smem, 5 if plan.rope else 3, pdl=True)


@implementations.register("mla_bmm_vc", backend="nvgpu", route="kernel")
def bind_vc(*, program, nc, aligned_x=False):
    return _bind(program, nc, aligned_x, lower_vc, "mla_bmm_vc")


@implementations.register("mla_bmm_kc", backend="nvgpu", route="kernel")
def bind_kc(*, program, nc, aligned_x=False):
    return _bind(program, nc, aligned_x, lower_kc, "mla_bmm_kc")


@implementations.register("mla_bmm_kc_rope", backend="nvgpu", route="kernel")
def bind_kc_rope(*, program, nc, aligned_x, table_rows):
    if not aligned_x or type(table_rows) is not int or table_rows <= 0:
        raise ValueError("invalid KC rotation binding")
    return _bind(program, nc, aligned_x, lower_kc, "mla_bmm_kc_rope", table_rows)


@implementations.register("mla_postmix_bmm", backend="nvgpu", route="kernel")
def bind_postmix(*, program, nc, head_major=True):
    problem = match_postmix(program, head_major=head_major)
    plan = lower_gathered_postmix(problem.heads, nc, head_major=head_major)
    if plan.problem != problem:
        raise ValueError("unsupported gathered postmix geometry")
    name, text = emit_bmm(plan, "mla_postmix_bmm" if head_major else "mla_mix")
    return Launcher(load_kernels(text), name, plan.grid, plan.block, plan.smem, 3, pdl=True)
