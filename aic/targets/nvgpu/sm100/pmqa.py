"""Bind paged MQA after verifying the full logits computation."""
import ctypes as ct
from functools import lru_cache

from aic.core.implementations import implementations
from aic.targets.nvgpu.runtime import Launcher, load_kernels
from aic.core.codegen.nvgpu.common.ptx import tensor_map_param
from aic.core.codegen.nvgpu.sm100.mla.pmqa import gen_pmqa_kernel
from aic.targets.nvgpu.common.contracts import verify_pmqa
from aic.core.codegen.nvgpu.sm100.mla.pmqa_lowering import lower_pmqa


@implementations.register("pmqa", backend="nvgpu", route="kernel")
def bind_pmqa(*, program, problem, sms, occupancy):
    verify_pmqa(program, problem)
    plan = lower_pmqa(problem, sms, occupancy, 4)
    name, text, smem = gen_pmqa_kernel(plan)
    if plan.persistent:
        module = load_kernels(text, patch=lambda ptx: tensor_map_param(ptx, 6, 256))
    else:
        module = load_kernels(text)
    return plan, Launcher(module, name, plan.grid, plan.block, smem, 6,
                          n_blobs=int(plan.persistent), pdl=True)


@lru_cache(maxsize=32)
def _maps(q, kv, n, pages, device=None):
    # TMA uses signed 32-bit coordinates in units of 128 bytes.
    if pages * 66 > 2**31:
        raise ValueError("paged MQA cache exceeds tensor map coordinate range")
    from aic.targets.nvgpu.cuda import encode_tensor_map
    from aic.core.codegen.nvgpu.sm100.mla.pmqa_lowering import map_layouts

    maps = [bytes(encode_tensor_map(base, *layout)) for base, layout in zip((q, kv), map_layouts(n, pages))]
    return (ct.c_ubyte * 256).from_buffer_copy(b"".join(maps))
