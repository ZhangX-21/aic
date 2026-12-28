# AIC architecture

AIC separates **what an operator computes** from **how a target executes it**. The importer defines each operation, fusion combines complete operations, and the target backend chooses an implementation. The same matrix product can run inside a larger graph or as a standalone program.

## Component responsibilities

For NVIDIA matrix multiplication, **Poly** maps a contraction within a graph and **Direct** matches a standalone product. Both share the same backend. Follow either column through the diagram to see how its kernel becomes part of an executable program.

![Six layers of AIC. Poly and Direct share scheduling, lowering and code generation, then package the kernel in GpuProgram or MatmulProgram for the CUDA runtime.](images/operator-architecture.svg)

At the entry layer, a module can explicitly call a library. The FX backend can keep unsupported operations in PyTorch while compiling other partitions. Both decisions happen before execution. Retrying a call after it has written to a buffer or initiated communication could repeat those effects.

### What each component hands off

These are responsibilities, and a single implementation can cover several of them. The links use matrix multiplication to show where the decisions live.

| Component | Owns | Hands off |
| --- | --- | --- |
| [Integration](../aic/integration/) | Framework operator names and adapters | Resolvers for existing framework calls |
| [Module](../aic/module/) | Weights, state, stream ordering and communication across calls | Inputs and dependencies for programs or libraries |
| [FX backend](../aic/backend.py) and [policy](../aic/policy.py) | Whole-graph compilation, partitioning and fallback | A callable for the graph or its supported regions |
| [Importer](../aic/importer/) | The formula, operand roles, rounding and ordered results of each operator | Linalg operations and their source bindings |
| [Fusion](../aic/fusion/) | Which complete operators can be grouped while preserving external uses | Ordered members, inputs and visible outputs |
| [Shared IR](../aic/core/linalg.py) | Logical arrays, statements, iteration domains and access maps | A program for matching and [statement rewrites](../aic/core/statement_lowering.py) |
| [Target backend](../aic/targets/) | Matching and implementation selection | A problem for a candidate route, or a decision to decline |
| [Problem](../aic/problems/matmul.py) | Logical dimensions, input types, accumulation and output precision | A device-independent description for scheduling |
| [Schedule](../aic/sched/select.py) | Algorithms, tile sizes, layouts and pipeline choices | Ordered candidates for the problem, options and target |
| [Lowering](../aic/core/codegen/nvgpu/matmul/lowering.py) | Instruction family, physical layout and resource checks | A legal plan or a rejection |
| [BackendPlan](../aic/core/codegen/nvgpu/matmul/simt/plan.py) | The selected implementation's physical constraints | Stable geometry and storage decisions for emission |
| [Codegen](../aic/core/codegen/) | Loads, computation, synchronization and stores | Kernel MLIR and launch metadata |
| [Dialects](../aic/core/dialects/) | Operation signatures, operands, results and region structure | Operations constructed through the shared builder |
| [IR builder](../aic/core/ir/builder.py) | SSA naming, value binding, scopes and insertion points | Bound values and ordered IR |
| [Executable program](../aic/targets/nvgpu/program.py) | Kernel order, output mapping, aliases and workspace lifetime | Launches with their buffer dependencies |
| [Runtime](../aic/targets/nvgpu/runtime.py) | Compilation, loading, device resources and argument binding | Execution on the current stream and any resulting errors |

### Operator boundaries

Consider `x = torch.addmm(bias, a, b)` followed by `y = torch.relu(x + residual)`. The [importer](../aic/importer/matmul.py) reuses the matrix multiplication and addition builders to define `addmm`. The fill, product and bias addition still belong to one original call.

With `AIC_COMPUTE_REGIONS=1`, the [AIC dialect](../aic/csrc/AIC.td) uses `aic.compute` and `aic.yield` to preserve supported operator boundaries on CUDA. If only `y` is needed, fusion can consider the whole chain. If the caller also returns `x`, that result must remain available. The [operator region tests](../tests/codegen/test_operator_regions.py) show how AIC can keep `addmm` intact and group just the final addition and ReLU.

### How Poly and Direct share a kernel implementation

Both routes read the same [logical program](../aic/core/linalg.py) and use [contraction matching](../aic/core/contraction.py). They share `MatmulProblem`, candidate selection and `lower_schedule`. Lowering selects SIMT, `mma.sync` or `tcgen05` for the chosen schedule. Each implementation emits a [MatmulKernel](../aic/core/codegen/nvgpu/matmul/kernel.py) containing the kernel body and launch parameters.

| Route | Entry in [matmul dispatch](../aic/targets/nvgpu/matmul/dispatch.py) | How the kernel is used |
| --- | --- | --- |
| Poly | `compile_contraction` | [Graph emission](../aic/core/codegen/nvgpu/matmul/contraction.py) wraps the kernel in a `KernelSpec`. The graph program coordinates buffers and launches with neighboring kernels. |
| Direct | `standalone_program` | [Standalone emission](../aic/core/codegen/nvgpu/matmul/compiler.py) builds a `MatmulProgram`. Its [binding code](../aic/targets/nvgpu/matmul/runtime.py) handles padding, workspace and optional split-K reduction. |

Other operator families reuse the same interfaces with different schedules. For example, the [RMSNorm importer](../aic/importer/norm.py) expresses the row statistics and normalization. The [Poly reduction path](../aic/core/codegen/nvgpu/reduction/poly.py) can combine them in one kernel when the reduction axis, layout and precision permit it.

## FX execution paths

PyTorch Dynamo and AOTAutograd supply an FX graph of ATen operations. Both CPU and NVIDIA backends consume MLIR Linalg. The following diagram shows how AIC selects a compilation path for an ordinary tensor graph.

<details>
<summary>Show CPU and NVIDIA compilation paths</summary>

```mermaid
flowchart TB
    accTitle: AIC compilation and execution
    accDescr: AIC imports supported FX graphs or partitions into MLIR Linalg. CPU programs lower to LLVM. NVIDIA programs generate and launch CUDA kernels. Unsupported operations stay in PyTorch.

    fx["torch.compile · ATen FX"] --> backend["AIC backend<br/>Whole graph or partitions"]
    backend -.-> eager["PyTorch eager<br/>Uncompiled operations"]
    backend --> importer["FX importer"]
    importer --> ir["MLIR Linalg"]

    subgraph cpu["CPU"]
        schedule["Schedule selection"]
        schedule --> base["Base<br/>Linalg operations"]
        schedule --> cpuPoly["Poly<br/>isl-scheduled loops"]
        base --> llvm["Lower to LLVM"]
        cpuPoly --> llvm
        llvm --> engine["MLIR execution engine"]
    end

    subgraph gpu["NVIDIA GPU"]
        program["Optional region fusion<br/>Extract logical program"]
        program --> direct["Direct<br/>Specialized kernels"]
        program --> gpuPoly["Poly<br/>Template or group mapping"]
        direct --> kernels["Generate and bind kernels"]
        gpuPoly --> kernels
        kernels --> runtime["Load PTX and launch on CUDA"]
    end

    ir --> schedule
    ir --> program

    classDef shared fill:#e8efff,stroke:#4565ac,color:#172e59
    classDef host fill:#e0f5ee,stroke:#29816b,color:#104b3e
    classDef device fill:#f2ebff,stroke:#8661bb,color:#442674
    classDef fallback fill:#f3f4f6,stroke:#788495,color:#303b4a,stroke-dasharray:4 3
    class fx,backend,importer,ir shared
    class schedule,base,cpuPoly,llvm,engine host
    class program,direct,gpuPoly,kernels,runtime device
    class eager fallback
```

</details>

### CPU example

After [building AIC](../README.md), run the [matrix multiplication example](../examples/matmul.py) from the repository root. Each run prints the paths of two MLIR files.

```bash
AIC_SCHEDULE=base python examples/matmul.py --dump-dir .cache/base
AIC_SCHEDULE=poly python examples/matmul.py --dump-dir .cache/poly
```

1. The first call to the compiled function sends a graph containing `aten.mm.default` to the [backend](../aic/backend.py). The [importer](../aic/importer/matmul.py) describes the product of a 37 × 53 matrix and a 53 × 29 matrix as a zero fill followed by a contraction. The result has shape 37 × 29.
2. With `base`, the [CPU program](../aic/targets/cpu/program.py) passes the imported MLIR to the lowering pipeline. Look for `linalg.matmul` in `0_input.mlir`.
3. With `poly`, AIC generalizes named Linalg operations and extracts [statements and access maps](../aic/core/linalg.py). The [scheduler](../aic/sched/poly.py) uses isl to order statement instances subject to memory dependencies. The [CPU emitter](../aic/core/codegen/cpu/emit.py) turns that order into loops over buffers. Look for `scf.for` in `0_input.mlir`. If scheduling declines the graph, AIC reports the reason and uses the original Linalg program.
4. Both routes reach the [CPU runtime](../aic/targets/cpu/runtime.py). It lowers the program to the LLVM dialect, writes `1_llvm.mlir`, and uses the MLIR execution engine to invoke the compiled function. The example checks the result against PyTorch.

### NVIDIA execution

The [GPU backend](../aic/targets/nvgpu/linalg.py) extracts a common logical program from Linalg. At compile time it normally tries [Direct](../aic/targets/nvgpu/direct.py) first for a complete match. It can also compile individual regions before trying [Poly](../aic/targets/nvgpu/poly.py), which supports whole-graph templates and groups of statements. Set `AIC_COMPILE_MODE=poly` to skip Direct.

## Optional framework integrations

The backend imports [AIC's SGLang bindings](../aic/integration/sglang/bindings.py) to register resolvers by operator name. Registration is lazy with respect to the external framework. The CPU examples above run without SGLang installed.

For example, when `AIC_MLP_MODULE=1` and the graph contains `sglang.module_mlp.default`, the resolver selects [the MLP entry point](../aic/module/mlp/mlp.py). The module manages weights, state, execution order and fallback. Using this path requires a compatible SGLang build that supplies the expected operator schemas and model interfaces. Tensor-parallel paths can also require [communication workspaces](../aic/module/communication/) on multiple devices.

## Extending AIC

Start with an exact ATen overload in the [importer registry](../aic/importer/registry.py). Implement the formula in its operator family and import any new registration module from [the importer package](../aic/importer/__init__.py). Test shape, dtype, rounding and output order before adding a specialized schedule.

Evaluate the existing Poly route first, including specialized schedules. Add a Direct implementation when the schedule cannot express the required operation or measurements show a gap. Check a supported shape and a case that the implementation must decline. Compare results against the original call, inspect the generated code to confirm which path ran, and measure both paths with the same inputs and precision.
