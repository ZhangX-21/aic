"""Bind standalone GEMM and complete contraction epilogues on the Direct route."""

import os

import torch

from aic.core.contraction import match_standalone_matmul
from aic.core.errors import LinalgUnsupported
from aic.core.implementations import implementations
from aic.sched.nvgpu.target import NvidiaTarget, resolve_chip
from aic.targets.nvgpu.common.memory import dense_input


def _matmul(problem, inputs, order, dump_dir):
    from aic.targets.nvgpu.matmul.dispatch import standalone_program
    from .runtime import bind_program

    tf32 = os.getenv("AIC_TF32") == "1"
    if (os.getenv("AIC_SMEM", "1") != "1"
            or os.getenv("AIC_SCHED") or os.getenv("AIC_CUBIN")):
        return None
    ai, bi = order
    a, b = inputs[ai], inputs[bi]
    target = NvidiaTarget(resolve_chip(os.getenv("AIC_CHIP"), a.device))
    if not target.supports_tcgen05:
        return None
    program = standalone_program(problem, target, tf32=tf32)
    if program is None:
        return None
    run = bind_program(program, target, dump_dir)
    from aic.sched.strategy import CompileMode, TilingMode, compile_mode, tiling_mode

    if os.getenv("AIC_MM_COMPARE_TORCH") != "1":
        return lambda *args: run(dense_input(args[ai]), dense_input(args[bi]))

    use_library = False
    if (target.is_sm100
            and compile_mode() == CompileMode.AUTO and tiling_mode() == TilingMode.DEFAULT
            and a.is_contiguous() and b.is_contiguous()):
        from .tune import prefer_torch_mm

        use_library = prefer_torch_mm(run, problem, a.device, tf32, program=program, chip=target.chip)

    def execute(*args):
        x, y = args[ai], args[bi]
        if use_library and torch.backends.cuda.matmul.allow_tf32 == tf32:
            with torch.autocast("cuda", enabled=False):
                return [torch.mm(x, y)]
        return run(dense_input(x), dense_input(y))

    execute.mm_backend = "torch" if use_library else "aic"
    return execute


def admit_original_epilogue(kinds, inputs):
    """Check a mixed FX fallback before compiling its pointwise suffix."""
    from aic.sched.nvgpu.sm100.matmul.policy import admit_original_epilogue as admit

    if not inputs or not all(isinstance(t, torch.Tensor) and t.is_cuda and t.dtype == torch.float32
                             and t.is_contiguous() and not t.is_neg() for t in inputs):
        return False
    if torch.cuda.get_device_capability(inputs[0].device) != (10, 0):
        return False
    tf32 = os.getenv("AIC_TF32") == "1" or torch.backends.cuda.matmul.allow_tf32
    return admit(kinds, tuple(tuple(t.shape) for t in inputs), tf32=tf32)


def _epilogue(problem, inputs, order, dump_dir, epilogue):
    from aic.sched.nvgpu.sm100.matmul.policy import direct_epilogue
    from aic.sched.strategy import CompileMode, TilingMode, compile_mode, tiling_mode

    from aic.core.codegen.nvgpu.matmul.compiler import emit_program
    from .runtime import bind_program

    if os.getenv("AIC_EPILOGUE", "1") != "1" or os.getenv("AIC_FUSE", "1") != "1":
        return None
    if not inputs[0].is_cuda or any(not x.is_contiguous() for x in inputs):
        return None
    if (compile_mode() == CompileMode.POLY or tiling_mode() != TilingMode.DEFAULT
            or os.getenv("AIC_SMEM", "1") != "1" or os.getenv("AIC_SCHED") or os.getenv("AIC_CUBIN")):
        return None
    target = NvidiaTarget(resolve_chip(os.getenv("AIC_CHIP"), inputs[0].device))
    if not target.is_sm100:
        return None
    schedule = direct_epilogue(problem, tf32=os.getenv("AIC_TF32") == "1")
    if schedule is None:
        return None
    run = bind_program(emit_program(problem, schedule, epilogue=epilogue, target=target), target, dump_dir)
    return lambda *args: run(*(dense_input(args[i]) for i in order))


@implementations.register(None, backend="nvgpu", route="direct")
def _compile_matmul(program, inputs, dump_dir, imported_root=None):
    if (not inputs or os.getenv("AIC_COMPILE_MODE") == "poly"
            or any(t.dtype != torch.float32 or t.device != inputs[0].device or t.layout != torch.strided
                   or any(type(d) is not int or d <= 0 for d in t.shape) for t in inputs)):
        return None
    try:
        # Older standalone callers pass an FX module. Use the same importer and
        # normalization as the backend, never FX patterns or a second dispatch.
        if isinstance(program, torch.fx.GraphModule):
            from aic.targets.nvgpu.linalg import read_linalg
            from aic.importer import UnsupportedOp, import_fx

            try:
                text, _ = import_fx(program, inputs, strided=True)
            except UnsupportedOp:
                return None
            program = read_linalg(text)
        if imported_root is not None:
            group = imported_root
            root = group.children[0] if group.children else group
            imported_root = root if (root.kind == group.kind and root.attr("family") == "contraction") else None
        matched = match_standalone_matmul(program, len(inputs), imported_root=imported_root)
        if matched is None:
            return None
        from aic.core.codegen.nvgpu.matmul.contraction import contraction_problem

        st, axes, order, tail = matched
        problem = contraction_problem(st, axes)
        a, b, _ = problem.buffer_shapes
        if tuple(inputs[order[0]].shape) != a or tuple(inputs[order[1]].shape) != b:
            return None
        if tail is not None:
            from aic.core.codegen.nvgpu.epilogue.matmul import MatmulEpilogue

            if not MatmulEpilogue.supports_split(tail):
                return None
            epilogue = MatmulEpilogue(program, st.out.array, tail)
            if any(list(inputs[i].shape) != arr.shape for i, arr in zip(order[2:], epilogue.extras, strict=True)):
                return None
            return _epilogue(problem, inputs, order, dump_dir, epilogue)
        return _matmul(problem, inputs, order, dump_dir)
    except LinalgUnsupported:
        return None
