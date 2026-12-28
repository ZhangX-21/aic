"""Physical plans and validation for SM100 WoA."""

from dataclasses import dataclass, field

from aic.problems.hca.woa import WoAProblem
from aic.sched.nvgpu.sm100.hca.woa import validate_woa


@dataclass(frozen=True)
class RingLayout:
    full: int
    empty: int
    done: int
    slot: int
    shared: int


def ring_layout(slot_bytes, slots, stages):
    if any(type(v) is not int for v in (slot_bytes, slots, stages)):
        raise ValueError("integer ring dimensions required")
    if slot_bytes % 1024 or stages < 2:
        raise ValueError("128-byte swizzle requires aligned slots and at least two stages")
    if min(slot_bytes, slots, stages) <= 0 or stages & (stages - 1) or slots % stages:
        raise ValueError("invalid SM100 pipeline ring")
    full = slots * slot_bytes
    done = full + 16 * stages
    if done + 16 + 1024 > 227 * 1024:
        raise ValueError("pipeline exceeds SM100 shared memory budget")
    # Two arrays of 64-bit barriers followed by done, TMEM slot and base alignment.
    return RingLayout(full, full + 8 * stages, done, done + 8, done + 16 + 1024)


@dataclass(frozen=True)
class RingPlan:
    slot_bytes: int
    slots_per_stage: int
    stages: int
    depth: int
    groups: int
    layout: RingLayout = field(init=False)

    def __post_init__(self):
        dims = self.slot_bytes, self.slots_per_stage, self.stages, self.depth, self.groups
        if any(type(v) is not int or v <= 0 for v in dims):
            raise ValueError("positive integer ring dimensions required")
        # Release group g-depth after committing g, before wrapping to its slot.
        if self.depth >= self.stages or self.depth > 7 or self.groups >= 2**31:
            raise ValueError("invalid cp.async distance or group count")
        layout = ring_layout(self.slot_bytes, self.slots_per_stage * self.stages, self.stages)
        object.__setattr__(self, "layout", layout)

    @property
    def shared(self):
        return self.layout.shared


@dataclass(frozen=True)
class WoASlot:
    weight: int
    activation: int
    weight_scale: int
    activation_scale: int
    size: int


@dataclass(frozen=True)
class WoAPlan:
    @property
    def weight_map(self):
        p = self.problem
        return 0, (p.k, p.groups * p.n), (p.k,), (128, 128)

    blocks: int
    columns: int
    ring: RingPlan
    problem: WoAProblem
    scales: int
    slot: WoASlot
    prefetch: int
    threads: int = 128


def lower_woa(p: WoAProblem, stages, ks, depth, scales=4, prefetch=4):
    validate_woa(p)
    if any(type(v) is not int for v in (stages, ks, depth, scales, prefetch)):
        raise ValueError("integer WoA configuration required")
    if ks <= 0 or not 1 <= prefetch <= min(32, p.k // 128):
        raise ValueError("invalid WoA tile or prefetch depth")
    if p.n % 128 or p.k % (128 * ks):
        raise ValueError("invalid WoA tile")
    if scales < ks or scales & (scales - 1) or scales > 8:
        raise ValueError("invalid TMEM scale sets")
    # Each slot holds weights, activations, and two 512-byte scale tiles.
    activation = 128 * 128
    weight_scale = activation + 16 * 128
    slot = WoASlot(0, activation, weight_scale, weight_scale + 512, weight_scale + 1024)
    ring = RingPlan(slot.size, ks, stages, depth, p.k // (128 * ks))
    columns = next(n for n in (32, 64, 128) if n >= 16 + 8 * scales)
    return WoAPlan(p.groups * (p.n // 128), columns, ring, p, scales, slot, prefetch)
