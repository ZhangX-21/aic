"""Physical plans and validation for SM100 TP4 collectives."""

from dataclasses import dataclass

from aic.core.dtypes import bfloat16, int32
from aic.problems.communication.agpush import PushProblem
from aic.problems.communication.oneshot_ar import OneShotProblem
from aic.core.errors import PolyUnsupported
from aic.sched.nvgpu.sm100.communication.agpush import push_threads, validate_push_world
from aic.sched.nvgpu.sm100.communication.oneshot_ar import MAX_ROWS, TP4_WIDTH, WORLD


@dataclass(frozen=True)
class PushPlan:
    blocks: int
    threads: int
    pdl: bool
    single_pass: bool
    vectors: int


def lower_agpush(p: PushProblem, *, counters, slot_bytes, broadcast=False, pdl=True, specialize=True):
    validate_push_world(p.world)
    if any(type(v) is not bool for v in (broadcast, pdl, specialize)):
        raise ValueError("expected boolean push options")
    if type(counters) is not int or not 0 < counters < 2**31:
        raise ValueError("requires nonempty epoch counters")
    lanes = 4 if broadcast else 8
    if (p.dtype != (int32 if broadcast else bfloat16) or type(p.elements) is not int
            or p.elements <= 0 or p.elements % lanes):
        raise ValueError("expected complete 16-byte push vectors of the requested type")
    vectors = p.elements // lanes
    if type(slot_bytes) is not int or slot_bytes % 16 or 16 * vectors > slot_bytes:
        raise ValueError("invalid 16-byte vector count or push slot capacity")
    # All users share the same two phases. Even idle blocks must flip their epoch.
    poll = vectors if broadcast else p.world * vectors
    if poll >= 2**31:
        raise ValueError("push indices exceed the supported range")
    threads = push_threads(counters, poll)
    # PushPlane forms both the first vector and the loop increment in i32.
    # The last active vector plus one stride must not wrap before the unsigned test.
    stride = counters * threads
    single_pass = specialize and poll <= stride
    if stride >= 2**32 or (not single_pass and stride + poll > 2**32):
        raise ValueError("push thread stride exceeds i32 coverage")
    return PushPlan(counters, threads, pdl and not broadcast, single_pass, vectors)


@dataclass(frozen=True)
class MulticastLayout:
    """Two banks of contiguous BF16 slots, one slot per rank in each bank."""
    world: int
    capacity: int
    width: int

    @property
    def slot_bytes(self):
        return self.capacity * self.width * 2

    @property
    def buffer_shape(self):
        return (2 * self.world * self.capacity, self.width)

    def rank_offset(self, rank):
        return rank * self.slot_bytes


BLOCK = 256


@dataclass(frozen=True)
class OneShotPlan:
    problem: OneShotProblem
    vectors: int
    slot_bytes: int
    grid: int


def validate_oneshot(problem, maxm):
    m, h = problem.rows, problem.width
    if (any(type(value) is not int for value in (m, h, problem.world, maxm))
            or not 1 <= m <= maxm <= MAX_ROWS or h != TP4_WIDTH or problem.world != WORLD):
        raise PolyUnsupported("OneShot requires TP4, width 4096 and 1..16 rows within capacity")


def lower_oneshot(problem, maxm, grid=None):
    validate_oneshot(problem, maxm)
    m, h = problem.rows, problem.width
    vectors = m * h // 8
    # All row counts sharing the counter must advance it by the same amount.
    required = -(-(maxm * h // 8) // BLOCK)
    if grid is None:
        grid = required
    if type(grid) is not int or grid != required:
        raise PolyUnsupported("OneShot grid must match the workspace capacity")
    layout = MulticastLayout(problem.world, maxm, h)
    return OneShotPlan(problem, vectors, layout.slot_bytes, grid)
