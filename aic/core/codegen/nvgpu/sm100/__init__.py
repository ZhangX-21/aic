"""SM100 shared mechanisms and kernel families."""

from aic.sched.nvgpu.target import NvidiaTarget


def is_sm100(chip):
    return NvidiaTarget(chip).is_sm100
