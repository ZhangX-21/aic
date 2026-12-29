---
name: aic-operator
description: >-
  Add, optimize or validate a single ATen overload, custom operator or internal pure function in AIC.
  Covers FX registration, Linalg formulas, composite computations inside one operator, scheduling,
  kernel generation, precision and performance for RMSNorm, Softmax, quantization, Matmul and other operators.
---

# AIC operator implementation and optimization

Identify the inputs, outputs and consumers of the actual call. One operator may contain several Linalg operations. Use [aic-fusion](../aic-fusion/SKILL.md) to combine independent nodes and [aic-module](../aic-module/SKILL.md) to replace stateful host calls.

## Eight steps to add an operator

1. **Define the contract.** Record the overload, shapes, strides, precision, aliases and ordered outputs of a [real call](references/implementation.md#1-identify-the-actual-workload).
2. **Establish a baseline.** Keep an independent numerical reference and the original call. Specify error limits, observable rounding and performance goals. For GPUs, use the [performance model](../aic-kernel-optimize/references/performance-model.md) to estimate work, memory traffic and parallelism.
3. **Express the semantics.** Follow [registration and input checks](references/implementation.md#registration-and-input-checks) to bind the actual target. Verify the generated Linalg, initial values, axes and broadcast maps.
4. **Choose an implementation.** Review [computation structure](references/implementation.md#5-find-the-smallest-change-from-the-computation-structure) and [selection criteria](../aic-compiler-design/references/dispatch.md#choosing-an-implementation) to find the first gap in existing support. For GPU kernels use [aic-kernel-optimize](../aic-kernel-optimize/SKILL.md) to compare tiles, pipelines and resource use.
5. **Generate and bind.** Trace [implementations in the same family](references/implementation.md#6-generation-reuse-and-binding) to the actual schedule, generated artifacts, argument binding and launch.
6. **Check results and rejection.** Follow [operator validation](references/validation.md) to verify all results, the implementation actually used and the original path for unsupported inputs.
7. **Tune.** Review [optimization hypotheses](references/optimization.md) and [diagnostic examples](references/findings.md). Check the selected GPU path and boundary shapes against [emitted code and measurements](../aic-kernel-optimize/references/validation.md).
8. **Run regression tests.** Apply [shared validation](../aic-compiler-design/references/validation.md) to affected callers. Report the supported range, how to disable the change and what remains untested.

## Choose a starting example

| Task | Entry point | Focus |
|---|---|---|
| Register a first elementwise operator | [FP32 square](scripts/square_example.py) | Schema, fake implementation, exact overload, FP16 rejection, contiguous and transposed inputs |
| Embedding, views, routing, FP8 or attention | [Find implementations by computation structure](references/implementation.md#5-find-the-smallest-change-from-the-computation-structure) | Access maps, observable outputs, specialized templates and multi-kernel reductions |
| Broadcasting, Softmax or composite computation | [Combine elementwise operations and reductions](references/implementation.md#combine-elementwise-operations-and-reductions) | Shared argument parsing, exact formula, reduction initializers and broadcast maps |
| Memory access and row reductions | [RMSNorm](references/examples/rmsnorm.md), [LayerNorm](references/examples/layer-norm.md) | Use of statistics, observable precision, rounding points, processing a whole row together and handling tails |
| RoPE, Hadamard or FP8 | [Row operator coverage](references/row-operators.md), [GroupQuant](../aic-compiler-design/references/codegen.md#4-trace-a-single-kernel-graph-template-with-groupquant) | Indirect indexing, packing, scale layout and same-shape inputs with different semantics |
| Contractions, instruction backends and workspaces | [Matmul example](references/examples/matmul/example.md), [backends](references/examples/matmul/backend.md), [single-call trace](references/examples/matmul/single-mm.md), [Split-K](references/examples/matmul/split-k.md) | Derive tiles from M/N/K mappings, compare in-graph and standalone paths and count auxiliary kernels |

Review changes to cross-layer interfaces with [aic-compiler-design](../aic-compiler-design/SKILL.md). Use the framework's schema and fake implementation in production. Keep test registrations in a separate test process.
