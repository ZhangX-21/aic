"""Load a split-KV override or select the target schedule."""

from pathlib import Path

from aic.core.dtypes import bfloat16, float16
from aic.core.errors import PolyUnsupported

from .ir import Program
from .nvgpu.common.attention import KV_ROWS, attention_schedule
from .state import checked_ops
from .strategy import manual_override


def schedule_for(info, chip=None):
    path = manual_override("AIC_ATTN_SCHED")
    if path:
        return Program.from_text(Path(path).read_text())
    return attention_schedule(info, chip)


_REQUIRED = {"attention", "promote.KV", "fragment.Q", "fragment.KV"}
_INSTRUCTIONS = {f"mma.m16n8k16.{dtype}": (_REQUIRED, set()) for dtype in (bfloat16, float16)}


def plan_of(prog):
    """Return only the split-KV settings actually implemented by the template."""
    ops = checked_ops(prog, _INSTRUCTIONS)
    att = ops["attention"]
    kv = ops["promote.KV"]
    if (tuple(ops["tile.block"]["sizes"]) != (att["heads"], att["bs"])
            or att["bs"] != KV_ROWS or att["softmax"] != "online" or att["splits"] <= 0
            or kv["space"] != "shared" or kv["copy"] != "cp.async" or kv["vec"] != 8
            or kv["pad"] != 8 or kv.get("swizzle") or len(ops["instr"]) != 1
            or ops["accumulate"] != {"operand": "O", "space": "register"}):
        raise PolyUnsupported("incompatible split-KV schedule")
    for operand, via in (("Q", "ldmatrix"), ("KV", "ldmatrix.trans")):
        if ops["fragment." + operand] != {"operand": operand, "via": via, "round": "none"}:
            raise PolyUnsupported("unsupported split-KV fragment")
    return att["heads"], kv["stages"], att["splits"], ops["instr"]["op"].rsplit(".", 1)[1]
