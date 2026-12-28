"""Closed ATen transpose and scaled matrix product over four caller inputs."""
import torch

from ..registry import Priority, fuse


def scaled_mm_call(nodes, transpose, mm):
    """Retain argument positions for the same binding with or without regions."""
    inputs = tuple(n for n in nodes if n.op == "placeholder")
    if (len(inputs) != 4 or nodes != (*inputs, transpose, mm, nodes[-1])
            or transpose.target is not torch.ops.aten.t.default or mm.args[1] is not transpose
            or nodes[-1].op != "output" or nodes[-1].args[0] not in (mm, (mm,), [mm])):
        return None
    operands = (mm.args[0], transpose.args[0], *mm.args[2:4])
    if set(operands) != set(inputs):
        return None
    return "_scaled_mm", tuple(inputs.index(x) for x in operands), 1


@fuse(pattern=("transpose", "scaled_mm"), kind="fp8_gemm", priority=Priority.SPECIAL)
def match_scaled_mm(groups, ctx):
    if groups != ctx.groups or ctx.trace is None:
        return False
    call = ctx.trace.closed_call()
    return call is not None and call[0] == "_scaled_mm"
