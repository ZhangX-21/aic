"""Match complete GPU templates, then map the remaining statement groups in order."""

import os

from aic.core.codegen.nvgpu.common.kernel import kernel_module_text
from aic.core.codegen.nvgpu.common.ptx import finalize_kernels
from aic.core.codegen.nvgpu.spec import kernel_symbol
from aic.core.dtypes import bfloat16, float16, float32, float8_e4m3fn
from aic.core.contraction import match_batched_contraction, match_contraction
from aic.core.dialects import arith
from aic.core.errors import PolyUnsupported
from aic.core.implementations import implementations
from aic.core.linalg import Program
from aic.targets.nvgpu.linalg import read_linalg
from aic.targets.nvgpu.runtime import Launcher, compile_module
from aic.sched.poly import check_parallel
from aic.sched.nvgpu.target import resolve_chip
from aic.problems.reduction import ReductionOp
from aic.fusion.reduce import match_colreduce, match_rowreduce
from aic.core.statement_lowering import fuse_elementwise, resolve_views
from aic.fusion.nvgpu import plain_operands, match_group
from aic.targets.nvgpu.common.softmax import fuse_softmax


def bind_fp8(program, n_inputs, out_shapes, dump_dir):
    """FP8 inputs require the dedicated whole-graph implementation."""
    groups = program.groups
    # Raw or flat IR has no fused group. Its tag only requests semantic replay.
    if len(groups) == 1:
        fp8 = groups[0].kind == "fp8_gemm" and groups[0].stmts == tuple(program.stmts)
    else:
        fp8 = any(getattr(st, "tag", None) == "fp8gemm:mm:0" for st in program.stmts)
    if fp8:
        from aic.targets.nvgpu.sm100 import tc100  # noqa: F401  register SM100 binding

        if len(out_shapes) != 1:
            raise PolyUnsupported("FP8 GEMM requires one output")
        bound = implementations.bind("fp8_gemm", backend="nvgpu", route="kernel", exact=True,
                                     program=program, dump_dir=dump_dir)
        if bound is None:
            raise PolyUnsupported("no FP8 GEMM implementation")
        return bound
    if any(float8_e4m3fn in t for _, t in program.func_args[:n_inputs]):
        raise PolyUnsupported("unsupported FP8 input graph")
    return None


def bind_attention(program, out_shapes, chip, dump_dir):
    if any(str(getattr(st, "tag", "")).startswith("attn:") for st in program.stmts):
        from aic.targets.nvgpu.common import attention  # noqa: F401

        bound = implementations.bind("mla_decode_fx", backend="nvgpu", route="kernel", exact=True,
                                     program=program, dump_dir=dump_dir, chip=chip, out_shapes=out_shapes)
        if bound is None:
            raise PolyUnsupported("unsupported attention implementation")
        return bound
    return None


def _require_plain(st, what):
    if not plain_operands(st):
        bad = [(o.array.dtype, o.array.strides, o.off) for o in st.ins + [st.out]
               if o.array is not None and not (o.array.plain_f32() and not any(o.off or []))]
        raise PolyUnsupported(f"{what} is implemented for dense float32 operands only; got (dtype, strides, slice offset) {bad}")


def _typed_rowreduce(st):
    """A row reduction over float32 / bf16 / fp16 operands (dense, strided or sliced) into a dense float32 output:
    emit_row loads every operand in its own element type and accumulates in float32."""

    if os.environ.get("AIC_REDUCE", "1") != "1" or getattr(st, "softmax", False) or not match_rowreduce(st):
        return False
    return st.out.array.plain_f32() and all(o.array is None or o.array.dtype in (float32, bfloat16, float16) for o in st.ins)


def _can_inline(producer, consumer):
    """Keep the dense conversion if the reduction cannot load the original layout."""
    return (all(it == "parallel" for it in consumer.iters)
            or plain_operands(producer) or _typed_rowreduce(consumer))


def map_stmt(prog, st, idx, block=(32, 8), zero_init=False, epilogue=None, init=None, norm=None, chip=None):
    if any(it != "parallel" for it in st.iters) or getattr(st, "softmax", False):
        if not _typed_rowreduce(st):
            _require_plain(st, "reduction / contraction / softmax kernel")
        if epilogue is not None:
            _require_plain(epilogue, "fused epilogue")
    chip = resolve_chip(chip)
    if os.environ.get("AIC_SMEM", "1") == "1":
        mb = match_batched_contraction(st) if os.environ.get("AIC_TF32", "0") == "1" else None
        if mb:
            from aic.targets.nvgpu.matmul.dispatch import compile_contraction

            check_parallel(st, [mb["batch"], mb["y"], mb["x"]])
            spec = compile_contraction(st, idx, mb, chip, zero_init)
            if spec is not None:
                return spec
        m = match_contraction(st)
        if m:
            from aic.targets.nvgpu.matmul.dispatch import compile_contraction

            check_parallel(st, [m["y"], m["x"]])
            from aic.core.codegen.nvgpu.epilogue.matmul import MatmulEpilogue

            epi = MatmulEpilogue(prog, st.out.array, epilogue) if zero_init and epilogue is not None else None
            spec = compile_contraction(st, idx, m, chip, zero_init, epi)
            if spec is not None:
                return spec
    if getattr(st, "softmax", False):
        axis, op = st.ndim - 1, ReductionOp.SOFTMAX
        init = epilogue = norm = None
    elif (op := match_rowreduce(st)) and os.environ.get("AIC_REDUCE", "1") == "1":
        axis = st.ndim - 1
        check_parallel(st, list(range(axis)))
    elif (op := match_colreduce(st)) and os.environ.get("AIC_REDUCE", "1") == "1":
        axis = st.ndim - 2
        check_parallel(st, [d for d in range(st.ndim) if d != axis])
        epilogue = norm = None
    else:
        from aic.core.codegen.nvgpu.generic.elementwise import gen_elementwise

        return gen_elementwise(prog, st, idx, block)

    from aic.core.codegen.nvgpu.reduction.poly import compile_reduction

    return compile_reduction(prog, st, idx, axis, op, chip, init, epilogue, norm)


def map_group(prog, group, block, chip=None, name_prefix=""):
    """Try the complete normalization first, keeping the smaller reduction as a fallback."""
    i = group.main
    symbol = kernel_symbol(i, name_prefix)
    st = prog.stmts[i]
    epi = prog.stmts[group.epilogue] if group.epilogue is not None else None
    if group.norm is not None:
        try:
            return map_stmt(prog, st, symbol, block, chip=chip, epilogue=epi, init=group.init, norm=prog.stmts[group.norm])
        except PolyUnsupported:
            pass
    return map_stmt(prog, st, symbol, block, chip=chip, zero_init=group.zero_init, epilogue=epi, init=group.init)


def _whole_graph(prog, idx, chip):
    """Load a specialized emitter only after the corresponding match succeeds."""
    from aic.targets.nvgpu.common import operators

    postmix = operators.match_postmix_quant(prog) or operators.match_postmix_rope_quant(prog)
    if postmix is not None:
        from aic.core.codegen.nvgpu.sm100.postmix import gen_postmix_quant

        spec = gen_postmix_quant(prog, postmix, idx=idx, chip=chip)
    elif (rope := operators.match_rope(prog)) is not None:
        from aic.core.codegen.nvgpu.templates.rope import gen_rope

        spec = gen_rope(prog, rope, idx=idx)
    elif (routing := operators.match_split_topk(prog)) is not None:
        from aic.core.codegen.nvgpu.sm100.split_topk import gen_split_topk

        spec = gen_split_topk(prog, routing, idx=idx, chip=chip)
    elif any(st.captures for st in prog.stmts):
        # Unverified captures must never reach an affine template.
        embedding = operators.match_embedding(prog)
        if embedding is None:
            raise PolyUnsupported("non-affine tensor access requires a dedicated schedule")
        from aic.core.codegen.nvgpu.templates.embedding import gen_embedding

        return gen_embedding(prog, embedding, idx=idx, chip=chip)
    elif (quant := operators.match_group_quant(prog)) is not None:
        from aic.core.codegen.nvgpu.templates.group_quant import gen_group_quant

        return gen_group_quant(prog, quant, idx=idx, chip=chip)
    elif (post := operators.match_mhc_post(prog)) is not None:
        from aic.core.codegen.nvgpu.sm100.mhc.post import gen_mhc_post

        return gen_mhc_post(prog, post, idx=idx, chip=chip)
    elif (pre := operators.match_mhc_pre(prog)) is not None:
        from aic.core.codegen.nvgpu.sm100.mhc.pre import gen_mhc_pre

        spec = gen_mhc_pre(prog, pre, idx=idx, chip=chip)
    elif (head := operators.match_hc_head(prog)) is not None:
        from aic.core.codegen.nvgpu.sm100.mhc.head import gen_hc_head

        spec = gen_hc_head(prog, head, idx=idx)
    else:
        return None

    # These templates keep intermediate values in registers instead of graph buffers.
    prog.arrays = list(spec.arrays)
    return spec


def build_gpu_module(prog, block=(32, 8), name_prefix="", chip=None):
    """One kernel per statement; a zero fill feeding a tensor-core contraction is folded into its accumulator init.
    name_prefix: kernel symbols become <prefix>_k<i> so that profilers can tell the generated kernels apart."""
    chip = resolve_chip(chip)
    spec = _whole_graph(prog, kernel_symbol(0, name_prefix), chip)
    if spec is not None:
        return kernel_module_text([spec])
    # Dedicated templates above emit packed FP8 conversion. The generic LLVM path
    # cannot legalize an E4M3 truncation, so decline before any destructive rewrite.
    if any(st.out.array.dtype == float8_e4m3fn and any(op[1] == arith.OpName.TRUNCF for op in st.body)
           for st in prog.stmts):
        raise PolyUnsupported("E4M3 conversion requires a dedicated kernel")
    # Save the original addmm products before pointwise inlining invalidates groups.
    # A partial lowering must leave the original FX call available as a whole.
    atomic_products = {id(st) for group in prog.groups for op in group.children or (group,)
                       if op.kind == "addmm" for st in op.stmts if match_contraction(st)}
    resolve_views(prog)
    fuse_softmax(prog)
    fuse_elementwise(prog, can_inline=_can_inline)
    specs, consumed, pos = [], set(), {}
    for i, st in enumerate(prog.stmts):
        if i in consumed:
            continue
        group = match_group(prog, i)
        spec = map_group(prog, group, block, chip, name_prefix)
        if id(st) in atomic_products and not getattr(spec, "epilogue", False):
            raise PolyUnsupported("addmm requires a complete bias writeback")
        # Only retire statements the selected kernel actually absorbed.
        if group.fill is not None and (getattr(spec, "zero_init", False) or getattr(spec, "folds_init", False)):
            specs[pos[group.fill]] = None
        if group.epilogue is not None and getattr(spec, "epilogue", False):
            consumed.add(group.epilogue)
            prog.arrays.remove(st.out.array)
        if getattr(spec, "norm", False):
            consumed.add(group.norm)
            reduced = group.epilogue if group.epilogue is not None else i
            prog.arrays.remove(prog.stmts[reduced].out.array)
        pos[i] = len(specs)
        specs.append(spec)
    return kernel_module_text([sp for sp in specs if sp is not None])


def prepare_graph(mlir_text, out_shapes, chip, dump_dir):
    """Read a fresh graph for a new alignment variant. Mapping mutates its statements."""
    prog = mlir_text if isinstance(mlir_text, Program) else read_linalg(mlir_text)
    n_inputs = len(prog.func_args) - len(out_shapes)
    if (n_inputs < 0 or len(prog.arg_shapes) != len(prog.func_args)
            or tuple(prog.arg_shapes[n_inputs:]) != out_shapes):
        raise ValueError("GPU output shapes disagree with the function signature")
    chip = resolve_chip(chip)
    specialized = bind_fp8(prog, n_inputs, out_shapes, dump_dir)
    if specialized is None:
        specialized = bind_attention(prog, out_shapes, chip, dump_dir)
    return prog, n_inputs, chip, specialized


def compile_kernels(prog, block, name, chip, arg_align, dump_dir):
    """Apply argument layout contracts before mapping, then load the selected module."""
    n_args = len(prog.func_args)
    align = list(arg_align) if arg_align is not None else [16] * n_args
    if len(align) != n_args or any(type(a) is not int or a <= 0 or a & (a - 1) for a in align):
        raise ValueError("expected one positive power-of-two byte alignment per GPU argument")
    positions = prog.argument_indices()
    for arr in prog.arrays:
        if arr.is_arg:
            arr.align = align[positions[arr.ssa]]
    for arr in prog.arrays:
        if arr.alias_of is not None:
            arr.align = arr.storage_root().align
    text, specs = build_gpu_module(prog, block, name_prefix=name, chip=chip)

    module = compile_module(text, chip, patch=lambda ptx: finalize_kernels(ptx, specs),
                            dump_dir=dump_dir, cubin=os.getenv("AIC_CUBIN"))
    return module, specs, align


def input_contracts(prog, specs, strided):
    """Return hard alignment guards and inputs eligible for a narrower variant."""
    # Only a standalone kernel can declare a hard input contract without
    # reconciling the access widths of other consumers.
    required = getattr(specs[0], "input_alignment", {}) if len(specs) == 1 else {}
    guards = {i: alignment for i in strided if (alignment := required.get(prog.func_args[i][0])) is not None}
    pointwise = specs and all(hasattr(spec, "elementwise_plan") for spec in specs)
    return guards, strided if pointwise else ()


def bind_kernel(module, spec):
    """Bind the kernel's declared argument ABI once the launch device is current."""
    if getattr(spec, "tensor_maps", None):
        from aic.targets.nvgpu.matmul.runtime import bind_tensor_maps

        return bind_tensor_maps(spec.tensor_maps, module, spec.name, spec, len(spec.arrays))
    return Launcher(module, spec.name, spec.grid, spec.block, spec.smem, len(spec.arrays),
                    getattr(spec, "scalars", ()), pdl=getattr(spec, "pdl", False))
