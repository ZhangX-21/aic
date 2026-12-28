"""Physical plans and validation for SM100 MLA batched products."""

from dataclasses import dataclass, replace

from aic.core.codegen.nvgpu.sm100.communication.lowering import PushPlan, lower_agpush
from aic.core.dtypes import bfloat16
from aic.problems.communication.agpush import PushProblem
from aic.problems.mla.bmm import MlaBmmProblem
from aic.sched.nvgpu.sm100.mla.bmm import supports_bmm_rows, vc_direct_input


@dataclass(frozen=True)
class MlaBmmPlan:
    problem: MlaBmmProblem
    nc: int
    grid: tuple
    block: tuple
    smem: int
    chunk: int
    output_stride: tuple
    postmix: bool = False
    head_major: bool = False
    rope: bool = False
    gate_pitch: int = 0
    gate_vectors: int = 0
    gate_offset: int = 0
    direct_x: bool = False
    x_pitch: int = 0
    matrix_x: bool = False
    rotary_vectors: int = 0
    split_rows: bool = False


def _validate_bmm_tile(p, nc, direct_x, aligned_x):
    if (any(type(v) is not int for v in (p.heads, p.k, p.n, p.head_stride, nc))
            or nc not in (32, 64) or type(direct_x) is not bool or type(aligned_x) is not bool):
        raise ValueError("invalid MLA BMM dimensions or tile")


def lower_kc(p, nc=64, *, rope=False, direct_x=False, aligned_x=False):
    _validate_bmm_tile(p, nc, direct_x, aligned_x)
    if not supports_bmm_rows(p.tokens) or (p.heads, p.k, p.n) != (16, 192, 512):
        raise ValueError("unsupported KC dimensions")
    if type(rope) is not bool or p.head_stride not in (192, 256):
        raise ValueError("invalid KC layout or tile")
    if rope and p.head_stride != 256:
        raise ValueError("KC rotation requires a 64-column suffix")
    # One thread owns eight BF16 values in the suffix of one token.
    vectors = (p.head_stride - p.k) // 8 if rope else 0
    if p.tokens * vectors > 2 * nc:
        raise ValueError("insufficient threads for KC rotation")
    plan = _plan(p, nc, 96, (p.n, p.heads * p.n, 1), rope=rope)
    if rope:
        plan = replace(plan, grid=(p.n // nc + 1, p.heads, 1))
    pitch = p.k * 2 + 16 if direct_x and aligned_x else 0
    return replace(plan, direct_x=direct_x, matrix_x=bool(pitch), x_pitch=pitch,
                   smem=plan.smem + p.tokens * pitch, rotary_vectors=vectors)


def lower_vc(p, nc=32, *, direct_x=False, aligned_x=False):
    _validate_bmm_tile(p, nc, direct_x, aligned_x)
    if not supports_bmm_rows(p.tokens) or (p.heads, p.k, p.n) != (16, 512, 256):
        raise ValueError("unsupported VC dimensions")
    if p.head_stride != 512:
        raise ValueError("invalid VC layout or tile")
    plan = _plan(p, nc, 64, (p.tokens * p.n, p.n, 1))
    # NC32 has exactly one 16-byte copy per thread per VC row.
    # Pad by four banks so the eight row groups load without conflicts.
    pitch = p.k * 2 + 16 if direct_x and aligned_x and nc == 32 else 0
    return replace(plan, direct_x=direct_x, x_pitch=pitch, smem=plan.smem + p.tokens * pitch)


def _plan(p, nc, chunk, stride, *, rope=False):
    # Each thread copies one 16-byte vector per 16 rows.
    if chunk % 16 or p.k % chunk or p.k // chunk > 8 or chunk // 16 > 16:
        raise ValueError("invalid async copy grouping")
    return MlaBmmPlan(p, nc, (p.n // nc, p.heads, 1), (2 * nc, 1, 1),
                      p.k * (2 * nc + 16), chunk, stride, rope=rope)


def lower_postmix(tokens, nc=32, *, head_major=False):
    # One batch per token. The left operand [16,64] is shared by all batches.
    if not supports_bmm_rows(tokens):
        raise ValueError("invalid postmix token count")
    p = MlaBmmProblem(16, tokens, 64, 256, 64)
    if type(nc) is not int or nc not in (32, 64) or type(head_major) is not bool:
        raise ValueError("invalid postmix layout or tile")
    return MlaBmmPlan(p, nc, (256 // nc, tokens, 1), (2 * nc, 1, 1),
                      64 * (2 * nc + 16), 64, (4096, 256, 1), True, head_major)


def lower_postmix_gate(tokens, nc=32, *, head_major=True):
    plan = lower_postmix(tokens, nc, head_major=head_major)
    # One 8-element vector per lane, one scale per four lanes.
    vectors = nc // 8
    pitch = (nc + 8) * 2
    rows = plan.problem.tokens
    if vectors % 4 or rows * vectors != plan.block[0]:
        raise ValueError("expected complete 32-channel gate groups")
    return replace(plan, gate_pitch=pitch, gate_vectors=vectors,
                   gate_offset=plan.smem, smem=plan.smem + rows * pitch)


def lower_gathered_postmix(tokens, nc, *, head_major=True):
    plan = lower_postmix(tokens, nc, head_major=head_major)
    # Two warps share each 16-column tile, one per eight-row half.
    # Halve the column width to keep the original CTA thread count.
    width = nc // 2
    return replace(plan, nc=width, direct_x=True, split_rows=True, chunk=32,
                   grid=(256 // width, tokens, 1), smem=64 * (2 * width + 16))


@dataclass(frozen=True)
class VcAgPlan:
    vc: MlaBmmPlan
    push: PushPlan
    vectors: int
    tiles: int
    smem: int


def lower_vc_ag(tokens, world, blocks, slot_bytes, nc=32):
    if type(tokens) is not int or type(nc) is not int:
        raise ValueError("VC gather requires integer geometry")
    p = MlaBmmProblem(tokens, 16, 512, 256, 512)
    # Four warps reuse each input row on the wider tile. Stage long batches once.
    vc = lower_vc(p, nc, direct_x=vc_direct_input(tokens, nc))
    if vc.direct_x:
        pitch = p.k * 2 + 16
        vc = replace(vc, x_pitch=pitch, smem=vc.smem + tokens * pitch)
    payload = PushProblem(world, p.heads * tokens * p.n, bfloat16)
    push = lower_agpush(payload, counters=blocks, slot_bytes=slot_bytes)
    return VcAgPlan(vc, push, push.vectors, p.heads * (p.n // nc), vc.smem + tokens * nc * 2)
