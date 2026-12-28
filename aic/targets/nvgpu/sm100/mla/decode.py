"""Explicit MLA ABI. Only module callers may request in-place rotation."""
from pathlib import Path

from aic.core.implementations import implementations
from aic.problems.mla.rope import Rope64Problem
from aic.problems.mla.norm_quant import NormQuantProblem
from aic.problems.mla.rms512 import Rms512Problem
from aic.problems.mla.sigmoid_gate_quant import GateQuantProblem
from aic.core.codegen.nvgpu.sm100.mla.bmm_lowering import lower_postmix_gate
from aic.core.codegen.nvgpu.sm100.mla.decode_lowering import (
    lower_rope64,
    lower_norm_quant,
    lower_rms512,
    lower_sigmoid_gate_quant,
)
from aic.core.codegen.nvgpu.common.kernel import module
from aic.targets.nvgpu.runtime import Launcher, load_kernels
from aic.core.codegen.nvgpu.sm100.mla.bmm import emit_postmix_gate
from aic.core.codegen.nvgpu.sm100.mla.rope import emit_rope64
from aic.core.codegen.nvgpu.sm100.mla.norm_quant import emit_norm_quant
from aic.core.codegen.nvgpu.sm100.mla.rms512 import emit_rms512
from aic.core.codegen.nvgpu.sm100.mla.sigmoid_gate_quant import emit_gate_quant


def _launch(text, name, grid, block, count, dump, smem=0):
    if dump:
        (Path(dump) / "gpu_kernels.mlir").write_text(module([text]))
    return Launcher(load_kernels(text), name, grid, block, smem, count, pdl=True)


@implementations.register("mla_qnorm", backend="nvgpu", route="mla_decode")
@implementations.register("mla_knorm", backend="nvgpu", route="mla_decode")
def _norm(group, inputs, tuning, dump):
    x, weight = inputs
    eps, = (s.scalar for s in group.stmts if hasattr(s, "scalar"))
    if group.kind == "mla_knorm":
        if x.size(1) != 512:
            return None
        p = lower_rms512(Rms512Problem(x.size(0), x.stride(0), eps), tuning)
        return _launch(emit_rms512(p), "mla_rmsnorm512", (p.blocks, 1, 1), (p.threads, 1, 1), 3, dump)
    p = lower_norm_quant(NormQuantProblem(x.size(0), x.size(1), x.stride(0), eps), tuning)
    return _launch(emit_norm_quant(p), "mla_rms_norm_quant", p.grid, p.block, 4, dump)


@implementations.register("mla_gatequant", backend="nvgpu", route="mla_decode")
def _gate(group, inputs, tuning, dump):
    x, gate = inputs
    p = lower_sigmoid_gate_quant(GateQuantProblem(*x.shape, x.stride(0), gate.stride(0)), tuning)
    return _launch(emit_gate_quant(p), "mla_sigmoid_gate_quant", p.grid, p.block, 4, dump)


@implementations.register("mla_rope", backend="nvgpu", route="mla_decode")
def _rope(group, inputs, tuning, dump):
    q, k, table, positions = inputs
    problem = Rope64Problem(q.size(0), q.size(1), k.size(1), q.stride(0), q.stride(1), k.stride(0), 64)
    p = lower_rope64(problem, tuning)
    return _launch(emit_rope64(p), "mla_rope64", p.grid, p.block, 4, dump)


@implementations.register("mla_mix_outputs", backend="nvgpu", route="mla_decode")
@implementations.register("mla_postmix_gate_quant", backend="nvgpu", route="mla_decode")
def _postmix_gate(group, inputs, tuning, dump):
    mix, attention, gate = inputs
    gathered = group.kind == "mla_postmix_gate_quant"
    tokens = attention.size(1 if gathered else 0)
    shape = (64, tokens, 256) if gathered else (tokens, 64, 256)
    if (mix.shape != (16, 64) or attention.shape != shape or gate.shape != (tokens, 4096)
            or not all(t.is_contiguous() for t in inputs)):
        return None
    plan = lower_postmix_gate(tokens, tuning, head_major=gathered)
    name, text = emit_postmix_gate(plan)
    return _launch(text, name, plan.grid, plan.block, 5 if gathered else 6, dump, plan.smem)
