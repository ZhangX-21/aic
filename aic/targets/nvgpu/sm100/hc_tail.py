"""Bind the HC and mHC tail signatures to the shared SM100 emitter."""

import os

import torch

from aic.core.semantics import current_selection
from aic.sched.nvgpu.target import resolve_chip
from aic.targets.nvgpu.common.memory import dense_input
from aic.targets.nvgpu.common.tail import valid_tail_inputs
from aic.core.implementations import implementations
from aic.core.errors import LinalgUnsupported
from aic.targets.nvgpu.linalg import read_linalg
from aic.problems.mhc.tail import HcTailProblem
from aic.targets.nvgpu.common.contracts import match_tail
from aic.importer.mhc.tail import import_tail


class HcTail:
    """k = HcTail(M); out, aux = k(x, residual, post, comb, fn, scale, base, w): x [M, H] bf16, residual [M, 4, H] bf16, post [M, 4] f32, comb
    [M, 4, 4] f32, fn [4, 4H] f32, scale [1] f32, base [4] f32, w [H] bf16 (all contiguous). aux is None when built without it."""

    def __init__(self, M, H=4096, aux=True, pdl=True, **kw):
        from aic.core.codegen.nvgpu.sm100.mhc.tail import gen_hc_tail
        from aic.targets.nvgpu.runtime import Launcher, PtxModule, kernels_ptx

        if kw.get("mhc") or not kw.get("with_post", True):
            raise ValueError("HcTail uses the original ten-pointer ABI")
        name, text, grid, block, smem = gen_hc_tail(M, H, aux, pdl=pdl, **kw)
        self.ptx = kernels_ptx(text)
        self.module = PtxModule(self.ptx)
        self.M = M
        self.H = H
        self.aux = aux
        self.launcher = Launcher(self.module, name, grid, block, smem, 10, pdl=pdl)

    def __call__(self, x, residual, post, comb, fn, scale, base, w):
        inputs = (x, residual, post, comb, fn, scale, base, w)
        if not valid_tail_inputs(self.M, self.H, inputs) or x.device.index != self.launcher.dev:
            raise ValueError("HC Tail inputs must match the compiled shape, dtype and CUDA device")
        if torch.cuda.current_device() != self.launcher.dev:
            raise ValueError("HC Tail requires the launch device to be current")
        x, residual, post, comb, fn, scale, base, w = map(dense_input, inputs)
        out = torch.empty(self.M, self.H, dtype=torch.bfloat16, device=x.device)
        aux = torch.empty_like(out) if self.aux else out
        self.launcher([residual, x, post, comb, fn, scale, base, w, out, aux])
        return out, (aux if self.aux else None)


def _import_problem(problem, regions):
    """Consume one local import. Flat Linalg keeps the scalar contract of its frozen input."""
    program = read_linalg(import_tail(problem, regions=regions))
    args = [a for a in program.arrays if a.is_arg]
    m, h = problem.M, problem.H
    outputs = args[8:]
    if (program.copies or len(outputs) != 1 + problem.aux or args[0].shape != [m, h]
            or any(a.shape != [m, h] for a in outputs)
            or program.func_args != [(a.ssa, a.mr()) for a in args]):
        raise LinalgUnsupported("invalid HC tail destination ABI")
    if not regions:
        return problem
    if len(program.groups) != 1:
        raise LinalgUnsupported("expected one HC tail region")
    group, = program.groups
    if (group.kind != "hc_tail_result" or group.attr("eps_outside_sqrt") != "true"
            or group.outputs != tuple(outputs)):
        raise LinalgUnsupported("invalid HC tail region")
    eps = tuple(group.attr(key) for key in ("norm_eps", "hc_eps", "rms_eps"))
    if None in eps:
        raise LinalgUnsupported("missing HC tail epsilon")
    return HcTailProblem(m, h, len(outputs) == 2, *map(float, eps))


@implementations.register("hc_tail", backend="nvgpu", route="kernel")
def bind_tail(*, problem, pdl, program=None, regions=None):
    if program is None and type(regions) is not bool:
        raise LinalgUnsupported("provide an HC tail program or request a local import")
    p = _import_problem(problem, regions) if program is None else match_tail(program, problem)
    return HcTail(p.M, p.H, p.aux, pdl=pdl, norm_eps=p.norm_eps, hc_eps=p.hc_eps, rms_eps=p.rms_eps)


@implementations.register("mhc_tail", backend="nvgpu", route="direct")
def compile_mhc_tail(program, inputs, dump_dir=None, imported_root=None):
    from aic.core.codegen.nvgpu.sm100.mhc.tail import gen_hc_tail
    from aic.targets.nvgpu.runtime import Launcher, load_kernels

    if not current_selection(program, imported=True):
        return None
    group = program.groups[0]
    if imported_root is not group or not group.children or not inputs or not inputs[0].is_cuda:
        return None
    device = inputs[0].device
    if (device.index != torch.cuda.current_device() or torch.cuda.get_device_capability(device) != (10, 0)
            or resolve_chip(os.getenv("AIC_CHIP"), device) not in ("sm_100", "sm_100a", "sm_100f")
            or torch.cuda.is_current_stream_capturing()):
        return None
    with_post = group.children[0].kind == "mhc_post"
    head, rms = group.children[-2:]
    m, h = head.outputs[0].shape
    bf, fp = torch.bfloat16, torch.float32
    signature = [((m, 4, h), bf), ((4, 4 * h), fp), ((1,), fp), ((4,), fp), ((h,), bf)]
    if with_post:
        signature[:1] = [((m, h), bf), ((m, 4, h), bf), ((m, 4, 1), fp), ((m, 4, 4), fp)]

    def valid(args):
        return len(args) == len(signature) and all(
            t.device == device and t.shape == shape and t.dtype == dtype and t.is_contiguous()
            for t, (shape, dtype) in zip(args, signature))

    if not valid(inputs):
        return None
    name, text, grid, block, smem = gen_hc_tail(
        m, h, aux=False, name=group.kind, pdl=False, mhc=True, with_post=with_post,
        norm_eps=float(head.attr("norm_eps")), hc_eps=float(head.attr("hc_eps")), rms_eps=float(rms.attr("eps")))
    module = load_kernels(text, dump_dir=dump_dir)
    launch = Launcher(module, name, grid, block, smem, len(inputs) + 1)

    def run(*args):
        if not valid(args) or torch.cuda.current_device() != device.index:
            raise ValueError("mHC signature changed after binding")
        out = torch.empty((m, h), device=device, dtype=bf)
        launch([*map(dense_input, args), out])
        return [out]

    return run
