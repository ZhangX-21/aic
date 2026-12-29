# Trace performance observations to AIC code

First verify the [generation path constraints](../../aic-compiler-design/references/codegen.md#inspect-the-generation-path) and [stage contracts](../../aic-compiler-design/references/contracts.md). Formulas, external layout, precision, and side effects remain unchanged. The following table locates a single change within the repository directory.

| Decision | Corresponding source code | Verification before and after optimization |
|---|---|---|
| Grouping and Binding | [FX Backend](../../../../aic/backend.py), [Direct](../../../../aic/targets/nvgpu/direct.py), [Poly](../../../../aic/targets/nvgpu/poly.py) | Real entry, covered statements, user, auxiliary kernel, full arguments, and rejection path |
| Scheduling Candidates | [Target](../../../../aic/sched/nvgpu/target.py), [Generic Scheduling](../../../../aic/sched/nvgpu/common), [SM100](../../../../aic/sched/nvgpu/sm100) | Tile, Warp, Fragment, Pipeline, Candidate Ordering, and Cache Key. Feasibility and empirical preference are separated |
| Physical plan | [Matrix multiply](../../../../aic/core/codegen/nvgpu/matmul/compiler.py), [reduction](../../../../aic/core/codegen/nvgpu/reduction/lowering.py), [element-wise](../../../../aic/core/codegen/nvgpu/generic/elementwise_lowering.py) | Resources, alignment, full write-back, tail tile, workspace, and synchronization constraints. Invalid candidates are rejected before emission |
| Emit instructions | [General components](../../../../aic/core/codegen/nvgpu/common), [Epilogue](../../../../aic/core/codegen/nvgpu/epilogue), [Whole graph template](../../../../aic/core/codegen/nvgpu/templates) | Generate accesses, computations, and writebacks as per the plan. Check register lifetime and actual instructions after inlining |
| Output and Execution | [Runtime](../../../../aic/targets/nvgpu/runtime.py), [CUDA Binding](../../../../aic/targets/nvgpu/cuda.py) | Symbols, Arguments, Dynamic Shared Memory, Cluster, Device, Stream, Replay, and Real Launch |

When changing the candidate order, retain the plan and generator. Without an instruction mechanism, verify target support, existing Builder, and dialect. Inline PTX in instruction microbenchmarks is used for isolation experiments and cannot directly replace production emission paths. If tuning requires changing the observable outcomes of the algorithm or narrowing fusion boundaries, return [single operator](../../aic-operator/SKILL.md) or [fusion](../../aic-fusion/SKILL.md) for re-evaluation.

## Hold one variable constant

Take GEMM as an example. First use [same plan snapshot](../../aic-compiler-design/references/rules.md#comparisons-with-fixed-artifacts) to check emission changes. Then use [actual dispatch](../../aic-operator/references/examples/matmul/single-mm.md) to check default scheduling. If dispatch changes, compare fixed candidates and default selection separately. For FP8, also check [offline ranking and target hardware binding](examples/fp8-gemm.md).
