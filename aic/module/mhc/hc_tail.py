"""Compile the HC tail kernel for a supported decode shape."""
import os

import torch


def compile_tail(m, h=4096, aux=True, pdl=True, **kwargs):
    from aic.core.implementations import implementations
    from aic.targets.nvgpu.sm100 import hc_tail  # noqa: F401
    from aic.problems.mhc.tail import HcTailProblem
    from aic.importer.common import finite_fp32

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("warm up HC tail before capture")
    problem = HcTailProblem(m, h, aux, **kwargs)
    if type(aux) is not bool or not all(finite_fp32(v) for v in (problem.norm_eps, problem.hc_eps, problem.rms_eps)):
        raise ValueError("invalid HC tail options")
    kernel = implementations.bind("hc_tail", backend="nvgpu", route="kernel", exact=True,
                                  problem=problem, pdl=pdl, regions=os.getenv("AIC_COMPUTE_REGIONS") == "1")
    if kernel is None:
        raise ValueError("no implementation for HC tail")
    return kernel
