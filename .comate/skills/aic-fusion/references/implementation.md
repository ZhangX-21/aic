# Eight steps to implement cross-operator fusion

Work from the repository root. First read [real dispatch](../../aic-compiler-design/references/dispatch.md). Distinguish between regular FX, existing model fusion calls, whole graph templates, and general statement-level rewriting. Save each step's output with the same case number.

## 1. Establish the original baseline

Record the original call, input distribution, precision, layout, aliasing, state writes, and performance targets. Save the original callable, results, Profiler, and cold-hot latency. Existing model fusion uses the original fused call as baseline, internal splitting is for analysis only. Estimate the traffic and launch difference between the original call and candidates using the [performance model](../../aic-kernel-optimize/references/performance-model.md).

## 2. Verify independent semantics

Use the actual FX graph to check overload and return order. If a single operator is missing, complete it according to the [single operator flow](../../aic-operator/SKILL.md). Use `import_fx(..., strided=True, compute_regions=True)` to inspect the kind, origin, scalar computation, and rounding points of each `aic.compute`. For regular CUDA entry points, explicitly set `AIC_COMPUTE_REGIONS=1`.

## 3. Identify the root and priority

Highlight independent contractions and reductions. Evaluate existing rules according to [priority and conflicts](iteration.md#priority-and-conflicts). Record anchors, final kind, intermediate quantities to eliminate, and external results. First confirm if existing general rules can cover the case. Avoid re-registering by activation name.

## 4. Prove iteration domain legality

Follow the [iteration domain check](iteration.md) to list read/write mappings, reduction axes, users, and external captures per edge. Prove that all outputs, edge tiles, and dependencies can be retained item by item. Provide one example that should match the input and one negative case that changes only one condition.

## 5. Register and verify the candidate

Select `pattern`, `root`, or `root_kind` via the [decorator interface](patterns.md#register-a-region-rule). Matchers are read-only. Schedule constraints and offline gains are handled by respective eligibility checks. Use `read_linalg(text, fuse_special=True)` to compare independent groups of Program, asserting kind, members, outputs, constants, and external users. Test peer conflicts, next rule availability after rejection, and disjoint groups.

## 6. Schedule and lower the computation

Follow the [template and statement mapping](patterns.md) to confirm the actual path. When designing a generic implementation, check Poly's iteration domain, tiling, synchronization, and existing templates. For specialized bindings, refer to Direct and the corresponding schedule separately. Determine input and output bindings, access layouts, tail tiles, workspace, and kernel order. Compare main loop changes, registers, residency, workspace, and eliminated reads and writes according to the [fusion cost](../../aic-kernel-optimize/references/strategies/fusion.md). Distinguish between Region match success and specific implementation executability. Atomic model calls select a full implementation before the first side effect.

## 7. Check generation and reuse

Trace the actual emission function according to [generation path check](../../aic-compiler-design/references/codegen.md#inspect-the-generation-path). Reuse loading, reduction, epilogue, quantization, or writeback components. Verify each statement absorbed by the template and remove only temporary variables no longer used. Keep existing Program and Runtime interfaces, record all reusers. Cross-check instructions, resources, and all launches against [actual emission](../../aic-kernel-optimize/references/profiling.md).

## 8. Validate and decide whether to enable the change

Run the [fusion validation](validation.md). Deliver support level, generate evidence, original measurements, and fallback switches based on input ranges. Retain the original implementation if there are unexplained degeneracies, inconsistent model results, or missing generation path evidence. Update affected tests, operator documentation, and architecture index.
