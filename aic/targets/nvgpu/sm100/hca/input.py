"""Standalone HCA input launchers."""

from aic.core.implementations import implementations
from aic.problems.hca.kvgate import KvGateProblem
from aic.problems.hca.qprep import QPrepProblem
from aic.core.codegen.nvgpu.sm100.hca.input_lowering import gate_layout, lower_qprep
from aic.core.codegen.nvgpu.common.ptx import tensor_map_param
from aic.targets.nvgpu.runtime import Launcher, load_kernels
from aic.core.codegen.nvgpu.sm100.hca.kvgate import emit_gate
from aic.core.codegen.nvgpu.sm100.hca.qprep import emit_qprep


@implementations.register("hca_qprep", backend="nvgpu", route="hca_input")
def query(group, inputs, tuning, dump):
    x, angles = inputs
    if len(group.outputs) != 1 or not all(arg.is_contiguous() for arg in inputs):
        return None
    plan = lower_qprep(QPrepProblem(heads=x.size(0), width=x.size(1), rotary=angles.size(1)), tuning)
    name, text = emit_qprep(plan)
    return Launcher(load_kernels(text, dump_dir=dump), name, plan.grid, plan.block, 0, 4)


@implementations.register("hca_kvgate", backend="nvgpu", route="hca_input")
def gate(group, inputs, tuning, dump):
    x, w = inputs
    if len(group.outputs) != 1 or x.stride(1) != 1 or not w.is_contiguous():
        return None
    plan = gate_layout(KvGateProblem(x.size(0), w.size(0), x.size(1), x.stride(0)), *tuning)
    name, text = emit_gate(plan)
    mod = load_kernels(text, ptx_version="ptx88", patch=lambda ptx: tensor_map_param(ptx, 5, 128), dump_dir=dump)
    launch = Launcher(mod, name, plan.launch.grid,
                      plan.launch.block, plan.shared, 5, n_blobs=1, pdl=True)
    return launch, plan.weight_map


@implementations.register("hca_qkv", backend="nvgpu", route="hca_input")
@implementations.register("hca_qnorm", backend="nvgpu", route="hca_input")
def prepare(group, tuning, dump):
    from aic.problems.hca.projection import QUpProblem
    from aic.core.codegen.nvgpu.sm100.projection.gate_up import emit_projection
    from aic.core.codegen.nvgpu.sm100.projection.lowering import lower_projection
    from aic.core.codegen.nvgpu.sm100.hca.qkv_prep import gen_qkv_prep_kernel, k_role, qnorm_quant

    from aic.core.codegen.nvgpu.sm100.hca.input_lowering import lower_qkv_prep

    problem, eps = tuning
    if len(group.outputs) != (6 if group.kind == "hca_qkv" else 7):
        return None
    plan = lower_qkv_prep(problem)
    if group.kind == "hca_qkv":
        name, text = gen_qkv_prep_kernel(plan, *eps)
        return Launcher(load_kernels(text, dump_dir=dump), name, (plan.blocks, 1, 1), (plan.threads, 1, 1),
                        plan.shared, 9, pdl=True)
    projection = lower_projection(QUpProblem(plan.problem.tokens))
    name, text, blocks, threads, smem = emit_projection(projection, prep=plan.problem,
                                                       q_eps=eps[0], kv_eps=eps[1], k_role=k_role, qnorm_quant=qnorm_quant)
    mod = load_kernels(text, ptx_version="ptx88", patch=lambda ptx: tensor_map_param(ptx, 10, 384), dump_dir=dump)
    return projection, mod, Launcher(mod, name, blocks, threads, smem, 10, n_blobs=1, pdl=True)


@implementations.register("hca_compress", backend="nvgpu", route="hca_input")
@implementations.register("hca_write", backend="nvgpu", route="hca_input")
@implementations.register("hca_store", backend="nvgpu", route="hca_input")
def compression(group, tuning, dump):
    from aic.core.codegen.nvgpu.sm100.hca.c128 import SMEM_C, SMEM_N, gen_c128c_kernel, gen_c128w_kernel, gen_nrs_kernel

    from aic.core.codegen.nvgpu.sm100.hca.input_lowering import lower_c128, lower_norm_store

    problem, _ = tuning
    if len(group.outputs) != (4 if group.kind == "hca_store" else 2):
        return None
    plan = lower_norm_store(problem) if group.kind == "hca_store" else lower_c128(problem)
    if group.kind == "hca_compress":
        name, text = gen_c128c_kernel()
        grid, threads, shared, count = plan.compress_grid, plan.compress_threads, SMEM_C, 5
    elif group.kind == "hca_write":
        name, text = gen_c128w_kernel(threads=plan.write_threads)
        grid, threads, shared, count = plan.write_grid, plan.write_threads, 0, 3
    else:
        name, text = gen_nrs_kernel(problem.eps, problem.page_bits)
        grid, threads, shared, count = plan.blocks, plan.threads, SMEM_N, 6
    return Launcher(load_kernels(text, dump_dir=dump), name, (grid, 1, 1), (threads, 1, 1), shared, count, pdl=True)
