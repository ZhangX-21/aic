"""Direct Indexer Q/K bindings, including the optional paged K destination."""

import os
from functools import lru_cache

import torch

from aic.core.implementations import implementations
from aic.core.semantics import current_selection
from aic.sched.nvgpu.target import resolve_chip


def indexer_workload(name, inputs, scalar, page):
    """Capture device and tensor metadata for offline schedule lookup."""
    from aic.sched.nvgpu.sm100.mla.indexer_policy import workload

    device = torch.cuda.get_device_name(inputs[0].device)
    layouts = [(list(t.shape), list(t.stride()), str(t.dtype)) for t in inputs]
    return workload(device, torch.version.cuda, name, layouts, scalar, page)


def _select_warps(path, kind, inputs, scalar, page):
    from aic.sched.nvgpu.sm100.mla.indexer_policy import select

    key = indexer_workload(kind, inputs, scalar, page)
    return select(path, key)


def _aligned_input(t, alignment):
    # FX guards the strides, but an offset or negative view can change at replay.
    if t.is_neg() or t.data_ptr() % alignment:
        return torch.empty_strided(t.shape, t.stride(), device=t.device, dtype=t.dtype).copy_(t)
    return t


@lru_cache(maxsize=32)
def _indexer_binary(plan, chip_override, maxreg):
    """Share immutable code across streams. The toolchain reads both overrides from the environment."""
    from aic.core.codegen.nvgpu.common.kernel import module
    from aic.targets.nvgpu.runtime import compile_to_ptx
    from aic.core.codegen.nvgpu.sm100.mla.indexer_k import gen_indexer_k_kernel

    name, body = gen_indexer_k_kernel(plan)
    text = module([body])
    return name, text, compile_to_ptx(text, "sm_100a", "ptx88")


def _indexer_abi(program, inputs, kind):
    """Match actual arguments against the proven function, including both destinations."""
    from aic.core.codegen.layout import canonical_strides
    from aic.targets.nvgpu.common.contracts import arguments
    from aic.importer.common import UnsupportedOp, element_type
    from aic.core.errors import PolyUnsupported

    if len(program.groups) != 1 or not current_selection(program):
        return False
    group, = program.groups
    if group.kind != kind or not group.members or group.stmts != tuple(program.stmts):
        return False
    try:
        args = arguments(program)
        if (len(args) != len(inputs) + 2 or tuple(group.outputs) != args[-2:]
                or any(a.strides is not None for a in group.outputs)):
            return False
        return all(t.device == inputs[0].device and t.layout == torch.strided
                   and list(t.shape) == a.shape and element_type(t.dtype) == a.dtype
                   and canonical_strides(t.shape, t.stride()) == a.strides
                   for t, a in zip(inputs, args[:-2], strict=True))
    except (UnsupportedOp, PolyUnsupported):
        return False


@implementations.register("indexer_k_prepare", backend="nvgpu", route="direct")
@implementations.register("indexer_k_prepare", backend="nvgpu", route="paged_store")
def compile_indexer_k(program, inputs, dump_dir=None, *, page=None, warps=None, policy_scalar=None):
    """Bind the pure two-output graph or its sole paged-store consumer. No writes during selection."""
    from pathlib import Path

    from aic.problems.mla.indexer_k import IndexerKProblem
    from aic.core.codegen.layout import strides
    from aic.core.codegen.nvgpu.sm100.mla.indexer_lowering import lower_indexer_k
    from aic.sched.nvgpu.sm100.mla.indexer_k import supports_indexer_k
    from aic.sched.strategy import CompileMode, compile_mode

    from aic.targets.nvgpu.runtime import Launcher, PtxModule

    if (compile_mode() == CompileMode.POLY or len(inputs) != 5 or not inputs[0].is_cuda
            or not _indexer_abi(program, inputs, "indexer_k_prepare")):
        return None
    group, = program.groups
    if (inputs[0].ndim != 2 or inputs[0].size(1) != 128 or inputs[0].dtype != torch.bfloat16
            or any(t.shape != (128,) or t.dtype != torch.float32 for t in inputs[1:3])
            or inputs[3].shape[1:] != (64,)):
        return None
    key = group.stmts[0].ins[0].array
    eps, = (st.scalar for st in group.stmts if hasattr(st, "scalar"))
    device = inputs[0].device
    if (torch.cuda.get_device_capability(device) != (10, 0)
            or resolve_chip(os.getenv("AIC_CHIP"), device) not in ("sm_100", "sm_100a", "sm_100f")):
        return None
    problem = IndexerKProblem(key.shape[0], strides(key)[0], page, eps)
    # The semantic match permits arbitrary input layouts. This kernel only
    # takes a row stride for K, with dense tables, vectors and outputs.
    if (not supports_indexer_k(problem) or strides(key)[1] != 1
            or inputs[3].shape[0] > 2**31 or any(not t.is_contiguous() for t in inputs[1:])):
        return None
    if policy_scalar is not None and (path := os.getenv("AIC_EB_INDEXER_POLICY")):
        warps = _select_warps(path, "indexer_k", inputs, policy_scalar, page)
        if warps is None:
            return None
    plan = lower_indexer_k(problem, warps)
    name, text, ptx = _indexer_binary(plan, os.getenv("AIC_SM100A_AS"), os.getenv("AIC_MAXREG"))
    if dump_dir:
        dest = Path(dump_dir)
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "gpu_kernels.mlir").write_text(text)
        (dest / "kernels.ptx").write_text(ptx)
    with torch.cuda.device(device):
        launch = Launcher(PtxModule(ptx), name, (plan.blocks, 1, 1), (plan.threads, 1, 1), 0, 7, pdl=True)
    if page is not None:
        return launch

    def run(key, weight, bias, frequencies, positions):
        with torch.cuda.device(device):
            values = key, weight, bias, frequencies, positions
            args = [_aligned_input(t, align) for t, align in zip(values, (8, 16, 16, 16, 8))]
            codes = torch.empty((problem.tokens, 128), dtype=torch.float8_e4m3fn, device=device)
            scales = torch.empty((problem.tokens,), dtype=torch.float32, device=device)
            launch([args[0], codes, scales, *args[1:]])
            return [codes, scales]

    return run


@implementations.register("indexer_q_prepare", backend="nvgpu", route="direct")
def compile_indexer_q(program, inputs, dump_dir=None, *, warps=None, policy_scalar=None):
    from aic.problems.mla.indexer_q import IndexerQProblem
    from aic.core.codegen.nvgpu.sm100.mla.indexer_lowering import lower_indexer_q
    from aic.targets.nvgpu.runtime import Launcher, load_kernels
    from aic.core.codegen.nvgpu.sm100.mla.indexer_q import gen_indexer_q_kernel

    if (len(inputs) != 4 or not inputs[0].is_cuda
            or not _indexer_abi(program, inputs, "indexer_q_prepare")):
        return None
    q, freq, pos, weight = inputs
    if (q.ndim != 3 or q.size(-1) != 128 or weight.shape != q.shape[:-1] or freq.shape[1:] != (64,)
            or q.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16):
        return None
    device = q.device
    if (torch.cuda.get_device_capability(device) != (10, 0)
            or resolve_chip(os.getenv("AIC_CHIP"), device) not in ("sm_100", "sm_100a", "sm_100f")
            or not all(t.is_contiguous() for t in (q, freq, pos)) or weight.stride(1) != 1
            or freq.shape[0] > 2**31):
        return None
    if policy_scalar is not None and (path := os.getenv("AIC_EB_INDEXER_POLICY")):
        warps = _select_warps(path, "indexer_q", inputs, policy_scalar, None)
        if warps is None:
            return None
    scale, = (st.scalar for st in program.stmts if hasattr(st, "scalar"))
    try:
        plan = lower_indexer_q(IndexerQProblem(q.size(0), q.size(1), weight.stride(0), scale), warps)
    except ValueError:
        return None
    name, text = gen_indexer_q_kernel(plan)
    with torch.cuda.device(device):
        launch = Launcher(load_kernels(text, dump_dir=dump_dir), name, (plan.blocks, 1, 1), (plan.threads, 1, 1), 0, 6, pdl=True)

    def run(q, freq, pos, weight):
        with torch.cuda.device(device):
            q, weight, freq, pos = [
                _aligned_input(t, align)
                for t, align in zip((q, weight, freq, pos), (8, 2, 16, 8))
            ]
            codes = torch.empty(q.shape, dtype=torch.float8_e4m3fn, device=device)
            weights = torch.empty((*q.shape[:2], 1), dtype=torch.float32, device=device)
            launch([q, codes, weight, weights, freq, pos])
            return [codes, weights]

    return run
