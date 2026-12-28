"""Decode explicit contraction schedules. Invalid overrides are reported to the caller."""

from pathlib import Path

from aic.core.errors import PolyUnsupported

from .ir import Program
from .nvgpu.common.schedule import MmaSyncSchedule, SimtSchedule
from .state import checked_ops
from .strategy import manual_override

_INSTRUCTIONS = {
    "fma": ({"tile.thread"}, set()),
    "mma.m16n8k8.tf32": ({"tile.warp", "promote.A", "promote.B", "fragment.A", "fragment.B"}, {"raster"}),
}


def active_plan():
    path = manual_override("AIC_SCHED", required=False)
    # Read once per compilation. A tuning tool can overwrite the same path.
    return Plan(Program.from_text(Path(path).read_text())) if path else None


class Plan:
    def __init__(self, prog):
        self.prog = prog

    def schedule(self, problem, *, tf32=None):
        ops = checked_ops(self.prog, _INSTRUCTIONS)
        ins = ops["instr"]
        fma = ins["op"] == "fma"
        if not fma and tf32 is False:
            raise PolyUnsupported("sched: explicit TF32 requires AIC_TF32=1")
        block = ops["tile.block"]["sizes"]
        unit = ops["tile.thread" if fma else "tile.warp"]["sizes"]
        if len(block) != 3 or len(unit) != 2 or block[0] % unit[0] or block[1] % unit[1]:
            raise PolyUnsupported("sched: require a 3D block evenly partitioned by a 2D tile")
        if ops["accumulate"] != {"operand": "C", "space": "register"}:
            raise PolyUnsupported("sched: contraction must accumulate C in registers")
        if fma:
            if len(ins) != 1:
                raise PolyUnsupported("sched: FMA does not support MMA pipeline flags")
            return SimtSchedule((*block, *unit), fold_zero=False)

        pa, pb = ops["promote.A"], ops["promote.B"]
        fa, fb = ops["fragment.A"], ops["fragment.B"]
        stages = pa["stages"]
        swizzle = bool(pa.get("swizzle", 0))
        for p in (pa, pb):
            if (p["space"] != "shared" or p["vec"] != 4 or p["stages"] != stages
                    or p["copy"] != ("cp.async" if stages >= 2 else "sync")
                    or bool(p.get("swizzle", 0)) != swizzle or (swizzle and p["pad"])):
                raise PolyUnsupported("sched: incompatible A/B shared-memory pipelines")
        if any(ins.get(key, 0) not in (0, 1) for key in ("multistage", "mbar", "pipe")):
            raise PolyUnsupported("sched: pipeline flags must be zero or one")
        multi = bool(ins.get("multistage"))
        mbar = bool(ins.get("mbar"))
        if (multi and stages < 3) or (mbar and not multi):
            raise PolyUnsupported("sched: invalid multistage or mbarrier pipeline")
        rounding = fa["round"]
        at = fa.get("at", "load")
        modes = {"rna": "cvt", "rna_int": "int", "rna_cutlass": "cutlass", "trunc": "cvt"}
        if (rounding not in modes or rounding != fb["round"] or at != fb.get("at", "load")
                or at not in ("load", "use", "mid") or (at != "load" and not multi)
                or fa["via"] not in ("ldmatrix", "lds") or fb["via"] != "lds"):
            raise PolyUnsupported("sched: incompatible fragment load or rounding")
        if stages < 2 and rounding != "rna":
            raise PolyUnsupported("sched: synchronous loads only implement cvt.rna")
        if swizzle and (fa["via"] != "ldmatrix" or stages < 2):
            raise PolyUnsupported("sched: swizzle requires staged ldmatrix loads")
        if stages >= 2 and (problem.k % 4 or problem.n % 4):
            raise PolyUnsupported("sched: explicit cp.async requires aligned N and K")
        opts = dict(stages=stages, pad_a=pa["pad"], pad_b=pb["pad"], swizzle=swizzle,
                    multistage=multi, mbar=mbar, frag_pipe=bool(ins.get("pipe")),
                    ldmatrix=fa["via"] == "ldmatrix", rna=rounding != "trunc",
                    rna_mode=modes[rounding], round_at=at)
        if "raster" in ops:
            group = ops["raster"]["group_m"]
            if group < 1:
                raise PolyUnsupported("sched: group_m must be at least 1")
            opts["group_m"] = group
        return MmaSyncSchedule((*block, block[0] // unit[0], block[1] // unit[1]), opts)
