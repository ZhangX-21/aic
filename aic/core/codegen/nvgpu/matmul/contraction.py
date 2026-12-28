"""Bind contraction operands and turn a backend's matmul kernel into a launch spec."""

from aic.problems.matmul import MatmulProblem
from aic.core.codegen.nvgpu.spec import KernelSpec, kernel_symbol

from .lowering import BackendPlan


def contraction_problem(st, m, epilogue=None):
    dims = (st.bounds[m[axis]] for axis in ("y", "x", "k"))
    a, b = (st.ins[m[key]].array for key in ("a", "b"))
    acc = st.out.array
    out = epilogue.output if epilogue else acc
    return MatmulProblem(*dims, a.dtype, b.dtype, acc.dtype, out.dtype)


def emit_contraction(st, idx, m, plan: BackendPlan, epilogue, emit, *, zero_init, batch=None):
    """Keep operands in caller order even when a backend computes the transposed product."""
    arrays = [st.ins[m["a"]].array, st.ins[m["b"]].array]
    arrays.extend([epilogue.output, *epilogue.extras] if epilogue else [st.out.array])
    name = kernel_symbol(idx)
    kernel = emit(plan, name, accumulate=not zero_init, epilogue=epilogue, arrays=arrays, batch=batch)
    spec = KernelSpec(name, kernel.text, arrays, kernel.grid, kernel.block, st, kernel.smem)
    spec.tensor_maps = kernel.tensor_maps
    spec.zero_init = zero_init and not kernel.requires_initial_output
    spec.epilogue = epilogue is not None
    if kernel.scalars:
        spec.scalars = list(kernel.scalars)
    return spec
