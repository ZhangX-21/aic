---
name: aic-module
description: >-
  Integrate, review or migrate a model module, custom operator or host call in AIC. Use for SGLang,
  MLA, HCA, MLP and mHC binding, weights, cache updates, multiple streams, communication, graph capture
  and fallback to the original call.
---

# AIC module integration and execution

Start from an actual call. Find the owner of the original callable and distinguish independently executable steps from computations inside a single call. If the target has yet to be identified, analyze measurements with [aic-model-optimize](../aic-model-optimize/SKILL.md).

## Integration workflow

1. **Map the boundary.** Trace the host call, Dynamo or AOT graph and actual binding through execution. Record argument roles, external users, ordered outputs, shared storage and the first side effect. Label inferences when a captured graph is unavailable.
2. **Derive the internal workload.** Resolve opaque calls to the actual module. Combine FX metadata, layer configuration, local weight shards and runtime state to establish operand shapes, layouts and precision. Verify dynamic sizes such as routed token counts per expert.
3. **Compare GPU designs before coding.** Use the [Roofline model](../aic-kernel-optimize/references/performance-model.md) for representative shapes. Weigh library reuse, individual operators, eligible fusions and specialized kernels by their effect on full call latency. Include copies, launches, collective waits and any overlap the design would lose.
4. **Choose an entry point.** Review [framework adapters and existing modules](references/implementation.md). Decide whether to sequence existing programs, replace an independent model node or compile an internal graph. Follow [architectural responsibilities](../aic-compiler-design/references/module.md). Use [aic-operator](../aic-operator/SKILL.md) for missing computations, [aic-fusion](../aic-fusion/SKILL.md) for independent nodes and [aic-kernel-optimize](../aic-kernel-optimize/SKILL.md) for GPU scheduling and code generation.
5. **Manage state.** Identify who owns weights, descriptors, workspaces, caches, streams and communication groups. Complete preparation before the first side effect as required by the [original call contract](../aic-compiler-design/references/contracts.md#the-original-call-defines-the-fallback-boundary). Never rerun a call after it has started.
6. **Validate.** Use [module validation](references/validation.md) to check success, rejection, execution errors and state updates separately. Report the actual binding, original call count, enabling flags and remaining gaps. Compare the predicted and measured kernel costs, then check full call latency and [end-to-end metrics](../aic-model-optimize/references/validation.md) where measurements are available.

## Examples by task

| Task | Focus |
|---|---|
| [SGLang prefill and decode](../aic-model-optimize/references/examples/sglang-modules.md) | Match an opaque FX call to a layer and derive internal shapes from weights, sharding and runtime data |
| [Troubleshooting decode modules](references/examples/decode.md) | HCA streams and caches, MLA projections and gather, mHC and Head, Dense MLP chain comparisons |
| [MLP and TP4](references/examples/mlp.md) | Layer lookup, weight refresh, plan warmup and agreement before reduction |
| [MLA Indexer K/Q](references/examples/indexer.md) | Paged writes, untouched slots, Q argument order and call-level fallback |
| [Host entry points for HCA, MLA and mHC](references/implementation.md#check-existing-modules-against-real-calls) | Flags, resolvers and resources available for this call |
| [HC Tail and HCA fusion boundaries](../aic-fusion/references/examples/hc-tail.md) | Keep an independent prefix with external readers and preserve complete synthetic calls |
