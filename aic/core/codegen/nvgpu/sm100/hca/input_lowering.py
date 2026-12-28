"""Physical plans and validation for SM100 HCA input processing."""

from dataclasses import dataclass

from aic.problems.hca.c128 import C128Problem, NormStoreProblem
from aic.problems.hca.kvgate import KvGateProblem
from aic.problems.hca.qkv_prep import QkvPrepProblem
from aic.problems.hca.qprep import QPrepProblem
from aic.sched.nvgpu.sm100.hca.c128 import validate_norm_store
from aic.sched.nvgpu.sm100.hca.kvgate import split_k, validate_kvgate


@dataclass(frozen=True)
class C128Plan:
    compress_grid: int
    compress_threads: int
    write_grid: int
    write_threads: int


def lower_c128(p: C128Problem) -> C128Plan:
    if any(type(n) is not int or not 0 <= n <= 65535 for n in (p.compress, p.write)):
        raise ValueError("unsupported c128 layout or launch geometry")
    # A warp covers 32 columns. A write CTA copies one complete 4 KiB row.
    return C128Plan(p.compress * (512 // 32), 512, p.write, 256)


@dataclass(frozen=True)
class NormStorePlan:
    blocks: int
    threads: int = 256


def lower_norm_store(p: NormStoreProblem):
    validate_norm_store(p)
    return NormStorePlan(p.rows)


@dataclass(frozen=True)
class KvGatePlan:
    grid: tuple
    block: tuple


def workspace_sizes(n):
    """FP32 split storage and one completion counter per panel."""
    panels = n // 16
    return 2 * panels * 32 * 2 * 4, panels


def lower_kvgate(p: KvGateProblem, box=16, warps=1) -> KvGatePlan:
    validate_kvgate(p, box, warps)
    return KvGatePlan((2 * p.n // 16 // warps, 1, 1), (32 * warps, 1, 1))


@dataclass(frozen=True)
class GateLayout:
    problem: KvGateProblem
    launch: KvGatePlan
    box: int
    warps: int
    split: bool
    token_tiles: int
    chunks: int
    x_offset: int
    barrier_offset: int
    warp_bytes: int

    @property
    def weight_map(self):
        p = self.problem
        return 0, (128, p.n, p.k // 64), (2 * p.k, 128), (128, 16 if self.split else 8, self.box)

    @property
    def shared(self):
        return self.warps * self.warp_bytes + 1024


def gate_layout(p, box=16, warps=1):
    launch = lower_kvgate(p, box, warps)
    split = split_k(p.t)
    tiles = (p.t + 7) // 8 if split else 2
    chunks = p.k // (128 if split else 64)
    x = chunks * (2048 if split else 1024)
    barrier = x + chunks * tiles * 1024
    # Align each warp's TMA swizzle region independently.
    size = (barrier + 8 * (chunks // box) + 1023) & ~1023
    return GateLayout(p, launch, box, warps, split, tiles, chunks, x, barrier, size)


@dataclass(frozen=True)
class QkvPrepPlan:
    problem: QkvPrepProblem
    blocks: int
    threads: int = 256
    shared: int = 256


def lower_qkv_prep(p: QkvPrepProblem):
    if type(p.page_size) is not int or p.page_size not in (128, 256):
        raise ValueError("expected 128 or 256 SWA slots per page")
    if any(type(x) is not int for x in (p.tokens, p.hidden, p.stride)) or p.tokens > 8 or p.stride > 1600:
        raise ValueError("expected 1 to 8 short decode rows")
    if p.tokens <= 0 or p.hidden != 1024 or p.stride < p.hidden + 512 or p.stride % 8:
        raise ValueError("expected aligned 1024 + 512 QKV rows")
    return QkvPrepPlan(p, p.tokens * 2)


@dataclass(frozen=True)
class QPrepPlan:
    problem: QPrepProblem
    grid: tuple
    block: tuple

    @property
    def chunk_stride(self):
        return 8 * 16  # eight lanes, one 128-bit store each

    @property
    def words_per_lane(self):
        return self.problem.width // (8 * 2)


def lower_qprep(problem, warps=1):
    if not all(type(n) is int for n in (problem.heads, problem.width, problem.rotary)):
        raise ValueError("QPrep requires static integer dimensions")
    if type(warps) is not int or problem.eps != 1e-6:
        raise ValueError("QPrep requires integer warp count and epsilon 1e-6")
    if (problem.heads, problem.width, problem.rotary) != (16, 512, 64) or warps not in (1, 2, 4):
        raise ValueError("QPrep needs 16 heads, width 512, rotary 64 and complete warp groups")
    return QPrepPlan(problem, (4 // warps, 1, 1), (32 * warps, 1, 1))
