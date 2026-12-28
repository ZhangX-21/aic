"""Physical plans and validation for SM100 projections."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from ..communication.lowering import MulticastLayout
from aic.problems.projection import GateProjection, OutputProjection
from aic.problems.hca.projection import QUpProblem
from aic.problems.mla.projection import MLA_SHAPES, MlaProjectionProblem
from aic.problems.mlp.projection import DownAllReduceProblem, DownProblem, GateUpProblem
from aic.problems.mla.wk_proj import WkProblem
from aic.core.errors import PolyUnsupported
from aic.sched.nvgpu.sm100.mlp.down import DOWN_WORLD
from aic.sched.nvgpu.sm100.projection.schedule import ProjectionSchedule, supports_projection_rows
from aic.sched.nvgpu.sm100.projection.select import projection_schedule, validate_projection_problem
from aic.sched.nvgpu.sm100.mla.wk_proj import supports_wk_rows


# Each rank publishes one eight-column BF16 vector per unit in a fixed slot.
DOWN_LAYOUT = MulticastLayout(DOWN_WORLD, 8, DownProblem.outputs)
DOWN_UNITS = DownProblem.outputs // 8
DOWN_SLOT_BYTES = DOWN_LAYOUT.slot_bytes


KG = 128  # K per TMA block
SG = 32  # K per scale group
WK = 8
STAGES = 4
ACC_STAGES = 3
SFB_STAGES = 4
BN = 16  # weight rows per tile
PHASE_BLOCKS = 2  # K blocks per ring stage
ATOM = 1024                # 8 rows x 128 B


def scale_pitch(k):
    """Row pitch (int32 words) of the scales in shared memory, an odd number of 16 byte chunks (HALOps ll_scale_pitch)."""
    words = (k // KG + 3) & ~3
    return words if words & 4 else words + 4


def smem_plan(M, N, K, bn=BN, wk=WK, stages=STAGES):
    wn = bn // 8
    kb = K // KG
    pitch = scale_pitch(K)
    p = {"kb": kb, "pitch": pitch}
    p["a_bytes"] = (8 * K + ATOM - 1) & -ATOM
    p["b_off"] = p["a_bytes"]
    p["stage_bytes"] = PHASE_BLOCKS * wn * ATOM                      # 2 k-blocks x bn rows x 128 B
    p["sfa_off"] = p["b_off"] + wk * stages * p["stage_bytes"]
    p["sfb_off"] = (p["sfa_off"] + 4 * 16 * pitch + 127) & ~127
    p["slot_ints"] = (bn * pitch + 31) & ~31
    p["bars_off"] = p["sfb_off"] + 4 * SFB_STAGES * p["slot_ints"]
    # barrier indices
    i = 0
    for n, c in (("a_full", kb), ("sfa_full", 1), ("sfb_full", SFB_STAGES), ("sfb_empty", SFB_STAGES), ("b_full", wk * stages),
                 ("b_empty", stages), ("acc_full", ACC_STAGES * wn), ("acc_empty", ACC_STAGES * wn)):
        p[n] = i
        i = i + c
    p["nbar"] = i
    p["acc_off"] = (p["bars_off"] + 8 * i + 15) & ~15
    p["acc_slot"] = 2 * wk * 32 * 2 * 4                              # bytes per accumulator column: 2 wk splits x 32 lanes x 2 floats
    p["total"] = p["acc_off"] + ACC_STAGES * wn * p["acc_slot"] + ATOM
    return p


@dataclass(frozen=True)
class ProjectionPlan:
    problem: MlaProjectionProblem | GateUpProblem | DownProblem | QUpProblem | GateProjection | OutputProjection
    schedule: ProjectionSchedule
    shared: Mapping[str, int]

    @property
    def threads(self):
        return 32 * ((self.schedule.tile_rows // 8) * (self.schedule.split_k + 1) + 1)

    @property
    def blocks(self):
        return min(self.schedule.grid, self.problem.outputs // self.schedule.tile_rows)

    @property
    def phases(self):
        return self.problem.features // (KG * PHASE_BLOCKS * self.schedule.split_k)

    def __post_init__(self):
        object.__setattr__(self, "shared", MappingProxyType(dict(self.shared)))
        if isinstance(self.problem, DownAllReduceProblem) and self.problem.world != DOWN_LAYOUT.world:
            raise PolyUnsupported("Down rank count does not match multicast layout")
        if self.threads > 1024:
            raise PolyUnsupported("projection CTA exceeds thread limit")
        if (isinstance(self.problem, DownAllReduceProblem)
                and self.blocks * (self.schedule.tile_rows // 8) != DOWN_UNITS):
            raise PolyUnsupported("Down multicast requires one tile per block")


def lower_projection(problem, *, rolled=False, sm_budget=None):
    schedule = projection_schedule(problem, rolled=rolled, sm_budget=sm_budget)
    return _bind_projection(problem, schedule)


def bind_projection(problem, schedule):
    """Check SM100 eligibility without selecting a replacement schedule."""
    validate_projection_problem(problem, rolled=schedule.rolled)
    return _bind_projection(problem, schedule)


def _bind_projection(problem, schedule):
    if (any(type(v) is not int or v <= 0 for v in
            (schedule.tile_rows, schedule.split_k, schedule.grid, schedule.stages))
            or type(schedule.rolled) is not bool):
        raise PolyUnsupported("invalid projection schedule")
    if isinstance(problem, MlaProjectionProblem):
        if (not supports_projection_rows(problem.rows)
                or type(problem.role) is not str or type(problem.outputs) is not int
                or type(problem.features) is not int
                or MLA_SHAPES.get(problem.role) != (problem.outputs, problem.features)):
            raise PolyUnsupported("invalid MLA projection geometry")
        if schedule.rolled and problem.role != "oproj":
            raise PolyUnsupported("only the MLA output projection can loop over phases")
        # The epilogue reduces split partials in order. Changing the number
        # of splits changes BF16 results even if the K dimension divides.
        if schedule.split_k != (8 if problem.role == "qkv_a" else 4):
            raise PolyUnsupported("unsupported MLA reduction order")
    # Two warp partials per split are reduced in order before BF16 rounding.
    if isinstance(problem, (GateProjection, OutputProjection)) and schedule.split_k != 4:
        raise PolyUnsupported("gated projections require eight ordered warp partials")
    tile, splits = schedule.tile_rows, schedule.split_k
    if (tile not in (16, 32) or splits not in (2, 4, 8) or problem.outputs % tile
            or problem.features % (KG * PHASE_BLOCKS * splits)):
        raise PolyUnsupported("invalid projection tile or incomplete K phase")
    shared = smem_plan(problem.rows, problem.outputs, problem.features, schedule.tile_rows,
                       schedule.split_k, schedule.stages)
    if shared["total"] > 227 * 1024:
        raise PolyUnsupported("Projection tile exceeds SM100 shared memory")
    return ProjectionPlan(problem, schedule, shared)


@dataclass(frozen=True)
class WkPlan:
    problem: WkProblem
    stages: int
    grid: tuple = (48, 1, 1)
    block: tuple = (32, 1, 1)
    cluster: tuple = (4, 1, 1)

    @property
    def panels_per_group(self):
        # Up to eight cp.async groups outstanding.
        return self.stages // 8

    @property
    def split_bytes(self):
        return self.problem.k * 2 // self.cluster[0]

    @property
    def panels(self):
        return self.split_bytes // 128

    @property
    def smem(self):
        return self.stages * 16 * 144 + 512


def lower_wk_proj(p: WkProblem, stages=16):
    # The public stages option explicitly selects the pipeline.
    if type(stages) is not int or stages not in (8, 16):
        raise ValueError("unsupported WK pipeline")
    if (any(type(x) is not int for x in (p.m, p.n, p.k, p.stride))
            or not supports_wk_rows(p.m) or p.k != 4096 or p.n != 192
            or not p.k <= p.stride <= 2**31 - 1 or p.stride % 8):
        raise ValueError("unsupported WK layout or pipeline")
    return WkPlan(p, stages)
