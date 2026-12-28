"""Adapt a matched attention graph to a compiled CUDA program."""

from pathlib import Path

from aic.core.codegen.nvgpu.attention.lowering import lower_schedule
from aic.targets.nvgpu.runtime import kernels_ptx
from .runtime import AttentionRuntime


def compile_attention(backend, plan):
    return tuple((kernels_ptx(text, plan.chip), smem, block, grid)
                 for text, smem, block, grid in backend.emit(plan))


class AttnProgram:
    def __init__(self, problem, dump_dir=None, chip=None):
        self.sched, backend, self.plan = lower_schedule(problem, chip)
        self.main, self.combine = compile_attention(backend, self.plan)
        self.runtime = AttentionRuntime(self.plan, self.main, self.combine)
        if dump_dir:
            Path(dump_dir, "attention.sched.mlir").write_text(self.sched.to_text())
            Path(dump_dir, "attention_main.ptx").write_text(self.main[0])

    def __call__(self, *inputs):
        return self.runtime(*inputs)
