"""Compile local projection math before binding any communication addresses."""
import ctypes

from aic.core.codegen.nvgpu.common.ptx import tensor_map_param
from aic.targets.nvgpu.runtime import Launcher, load_kernels
from aic.core.codegen.nvgpu.sm100.projection.gate_up import emit_projection
from aic.core.codegen.nvgpu.sm100.projection.lowering import BN, DOWN_SLOT_BYTES, KG, PHASE_BLOCKS, SG, lower_projection, scale_pitch
from aic.core.implementations import implementations
from aic.targets.nvgpu.common.collective import check_peer_addresses
from aic.problems.projection import GateProjection, OutputProjection
from aic.problems.hca.projection import QUpProblem
from aic.problems.mla.projection import MlaProjectionProblem
from aic.problems.mlp.projection import DownAllReduceProblem, DownProblem, GateUpProblem


def bind_projection(problem, *, addresses=(), rolled=False):
    plan = lower_projection(problem, rolled=rolled)
    if isinstance(problem, DownAllReduceProblem):
        check_peer_addresses(problem.world, DOWN_SLOT_BYTES, addresses)
    elif addresses:
        raise ValueError("local projection cannot publish peer slots")
    name, text, blocks, threads, smem = emit_projection(plan)
    pointers = 3 if addresses or isinstance(problem, OutputProjection) else 2
    mod = load_kernels(text, ptx_version="ptx88", patch=lambda ptx: tensor_map_param(ptx, pointers + len(addresses), 384))
    launch = Launcher(mod, name, blocks, threads, smem, pointers, scalars=addresses, n_blobs=1, pdl=True)
    return plan, mod, launch


@implementations.register("down_allreduce", backend="nvgpu", route="kernel")
def bind_down(*, problem, targets, local):
    if not isinstance(problem, DownAllReduceProblem):
        raise ValueError("expected Down all-reduce")
    return bind_projection(problem, addresses=(*targets, local))


@implementations.register("mla_projection", backend="nvgpu", route="kernel")
def bind_mla_projection(*, problem, rolled=False):
    if not isinstance(problem, MlaProjectionProblem):
        return None
    return bind_projection(problem, rolled=rolled)


@implementations.register("local_projection", backend="nvgpu", route="kernel")
def bind_local_projection(*, problem, rolled=False):
    if isinstance(problem, DownAllReduceProblem):
        return None  # never drop peer publication by selecting the local Down path
    if not isinstance(problem, (GateUpProblem, DownProblem, GateProjection, QUpProblem, OutputProjection)):
        return None
    return bind_projection(problem, rolled=rolled)


def encode_tensormaps(M, N, K, bases, bn=BN):
    """A [M, K] e4m3 (box 128 x 8), W [N, K] e4m3 viewed as [K / 128, N, 128] (box 128 x bn x 2), sfb [N, K / 128] int32 words (box pitch x bn);
    all 128 B swizzle except sfb. 3 x 128 bytes."""
    from aic.targets.nvgpu.cuda import encode_tensor_map

    def enc(dtype, dims, strides, box, swizzle, base):
        return bytes(encode_tensor_map(base, dtype, dims, strides, box, swizzle))

    pa, pw, ps = bases
    data = (enc(0, (K, M), (K,), (KG, 8), 3, pa) + enc(0, (KG, N, K // KG), (K, KG), (KG, bn, PHASE_BLOCKS), 3, pw)
            + enc(3, (K // KG, N), (K // SG,), (scale_pitch(K), bn), 0, ps))
    return (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
