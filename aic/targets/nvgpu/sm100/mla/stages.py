"""Bind the verified cache and rotation stages to the local decode ABIs."""
from aic.targets.nvgpu.runtime import Launcher, load_kernels
from aic.core.codegen.nvgpu.sm100.mla.fusion import SMEM, emit_kvprep, emit_query_rope
from aic.core.implementations import implementations
from aic.problems.mla.kvprep import KvPrepProblem
from aic.core.codegen.nvgpu.sm100.mla.cache_lowering import lower_kvprep
from aic.core.codegen.nvgpu.sm100.mla.decode_lowering import lower_query_rope


def _prepare(problem, with_query):
    plan = lower_kvprep(problem, with_query=with_query)
    if (problem.stride, problem.hidden, problem.cache_stride, problem.loc64, problem.parts) != (
            1600, 1024, 656, False, False):
        raise ValueError("unsupported local KV layout")
    return _launch_prep(plan)


def _launch_prep(plan):
    name, text = emit_kvprep(plan=plan)
    return Launcher(load_kernels(text), name, plan.grid, plan.block, SMEM, 8 if plan.with_query else 6, pdl=True)


@implementations.register("mla_kvprep_standalone", backend="nvgpu", route="kernel")
def bind_standalone(*, problem):
    if not isinstance(problem, KvPrepProblem):
        return None
    return _launch_prep(lower_kvprep(problem))


@implementations.register("mla_kvprep", backend="nvgpu", route="kernel")
def bind_store(*, problem):
    return _prepare(problem, False)


@implementations.register("mla_kvprep_query", backend="nvgpu", route="kernel")
def bind_both(*, problem):
    return _prepare(problem, True)


@implementations.register("mla_query_rope", backend="nvgpu", route="kernel")
def bind_rotation(*, tokens):
    plan = lower_query_rope(tokens)
    name, text = emit_query_rope(plan)
    return Launcher(load_kernels(text), name, plan.grid, plan.block, 0, 6, pdl=True)
