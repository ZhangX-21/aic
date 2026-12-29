---
name: aic-fusion
description: >-
  Design, implement or debug cross-operator fusion in AIC. Use for P0 through P3 candidates involving
  independent nodes, @fuse rules, FusionRequest scope, conflicts, external users and verification
  of which writes, kernel launches and synchronizations the backend actually eliminates.
---

# AIC cross-operator fusion

Mark independently executable calls, their consumers and the reads and writes to eliminate on the original graph. Use [aic-operator](../aic-operator/SKILL.md) for primitives inside one composite call and [aic-module](../aic-module/SKILL.md) for host-owned caches, communication and fallback. A single model call can still contain a pure computation graph suitable for fusion.

## Choose a task

- **Add a rule.** Follow the [implementation workflow](references/implementation.md) to identify the anchor and rejection conditions. Check [general grouping and scope](references/iteration.md) first. Use [region registration](references/patterns.md#register-a-region-rule) when the combination needs additional semantics.
- **Diagnose a missed fusion.** Trace [dispatch](../aic-compiler-design/references/dispatch.md) to the entry point. Check the original region, selected members, backend binding and [statement absorption](references/patterns.md). Distinguish candidate rejection from failure to bind a selected candidate.
- **Design a GPU implementation.** Use [aic-kernel-optimize](../aic-kernel-optimize/SKILL.md) to estimate [fusion costs](../aic-kernel-optimize/references/strategies/fusion.md) before scheduling. Compare the main loops, resource use and writeback before and after fusion.
- **Measure the benefit.** Follow [fusion validation](references/validation.md) to check outputs, negative cases, auxiliary kernels and temporary storage. Verify launch counts independently of logical group counts. For model metrics see [aic-model-optimize](../aic-model-optimize/SKILL.md).

## Examples by candidate type

| Priority | Example | What to verify |
|---|---|---|
| P0 | [HC Tail and HCA](references/examples/hc-tail.md) | Required chain, optional prefix, external reads, shared implementation and state boundaries |
| P0 | [Indexer K/Q](references/examples/indexer.md) | Specialized closed chains, complete binding and atomic fallback to the original call |
| P1 | [Matmul + Add + ReLU](references/examples/contraction.md) | A contraction root absorbs consumers. The epilogue runs after Split-K reduction. |
| P2 | [Mul + Sum + ReLU](references/examples/reduction.md) | A single-result reduction expands in both directions along a restricted chain. |
| P3 | [Add + Abs + Neg](references/examples/elementwise.md) | Unary and binary elementwise chains with broadcast inputs |

When a value has other users, first prove that all externally visible results survive. Use the [original call contract](../aic-compiler-design/references/contracts.md#the-original-call-defines-the-fallback-boundary) to decide whether a smaller scope is legal. Retain statements and temporaries until you prove the implementation absorbs them.
