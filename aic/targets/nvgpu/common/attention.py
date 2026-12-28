"""Bind a proven decode graph in the caller's parameter order."""
import torch

from aic.core.dtypes import bfloat16, float16
from aic.core.implementations import implementations
from aic.problems.attention import AttentionProblem
from aic.core.semantics import current_selection, verify_import
from aic.importer.replay import attention_source
from aic.core.errors import PolyUnsupported

from .contracts import arguments, contract


@contract
def match_attention(prog):
    a, b, output = arguments(prog)
    kv, = [arr.view[0] for arr in prog.arrays if hasattr(arr, "view")]
    ki = 0 if kv is a else 1
    q = (b, a)[ki]
    batch, heads, features = q.shape
    tokens = kv.shape[1]
    if (min(batch, heads, tokens) <= 0 or features != 576 or kv.shape != [batch, tokens, features]
            or output.shape != [batch, heads, 512] or q.dtype != kv.dtype):
        raise PolyUnsupported("unsupported decode layout")
    dtype = {float16: torch.float16, bfloat16: torch.bfloat16}[q.dtype]
    scale, = [s.scalar for s in prog.stmts if getattr(s, "tag", None) == "attn:scale:0"]
    transposed = any(getattr(s, "tag", None) == "attn:tq:0" for s in prog.stmts)
    problem = AttentionProblem(batch, heads, tokens, q.dtype, scale, 1 - ki, ki,
                               "transposed" if transposed else "textbook")
    problem.validate_inputs()
    signature = ("mla_decode_fx", ((1, 2),) * (2 if transposed else 1),
                 1 if transposed else 2, (2, 0, output.shape[-1]))
    if not current_selection(prog, call=signature):
        inputs = [torch.empty(x.shape, dtype=dtype, device="meta") for x in (a, b)]
        source = attention_source(inputs, 1 - ki, transposed, scale, output.shape[-1], regions=bool(prog.groups))
        if any(group.children for group in prog.groups):
            # Reproduce logical epilogue grouping without trusting caller-supplied membership.
            from aic.targets.nvgpu.linalg import read_linalg
            from aic.core.semantics import verify_program

            verify_program(prog, read_linalg(source, fuse_special=True))
        else:
            verify_import(prog, source)
    return problem


@implementations.register("mla_decode_fx", backend="nvgpu", route="kernel")
def bind_attention(program, dump_dir, chip, out_shapes):
    from aic.targets.nvgpu.attention.program import AttnProgram

    problem = match_attention(program)
    if len(out_shapes) != 1 or list(out_shapes[0]) != [problem.B, problem.H, 512]:
        raise PolyUnsupported("attention output ABI")
    return AttnProgram(problem, dump_dir, chip)
