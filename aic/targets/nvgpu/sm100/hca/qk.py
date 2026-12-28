"""Standalone QK binding for the single-CTA tensor-memory implementation."""
from aic.targets.nvgpu.runtime import Launcher, load_kernels
from aic.core.codegen.nvgpu.sm100.hca.qk import gen_qk_kernel
from aic.core.implementations import implementations
from aic.targets.nvgpu.common.hca_qk import match_qk
from aic.core.codegen.nvgpu.sm100.hca.lowering import lower_qk


@implementations.register("hca_qk", backend="nvgpu", route="kernel")
def bind_qk(*, source, regions):
    plan = lower_qk(match_qk(source, regions=regions))
    name, text = gen_qk_kernel(plan)
    return Launcher(load_kernels(text), name, (1, 1, 1), (plan.threads, 1, 1), plan.shared_bytes, 3)
