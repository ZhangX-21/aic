# AIC compilation contracts

**Importer is responsible for defining the computational semantics, Fusion is responsible for combining the computational semantics, and the backend is responsible for consuming the computational semantics.**

This page describes the information and constraints passed to downstream stages. Independent operators and intra-graph computations can share these responsibilities. Simple operators allow merging implementation steps, with specific Python types determined by each backend. Actual entry points, switches, and exception handling are described in [compilation dispatch](dispatch.md).

## Reusing primitive computations in composite operators

**Basic computations are composable, original operator boundaries are independent, and computational semantics are defined once.** When adding, migrating, or reviewing, first determine from real calls whether it is a single composite operator or multiple independent operators. Two graphs with the same computation formula can have different replacement boundaries.

1. **Importer reuses base computation.** At the registration entry, parse overload, default arguments, and FX arguments. The base builder function receives emitter, values, and explicit semantic parameters to generate real Linalg. Independent operator entries and composite operator calls use the same builder function. When reusable interfaces are missing, extract from existing lowerings to avoid copying formulas, faking FX nodes, or recursively calling the registration entry. The builder function does not depend on specific FX nodes, does not create Operator Regions, and does not decide on fusion, scheduling, or device eligibility.
2. **Wrap each original call once.** With regions enabled, the shared import path creates one outer `aic.compute` for each supported pure operator. Record `op_kind`, provenance, input roles and ordered results. Emit the underlying primitives in the same body. Never nest `aic.compute`. Preserve axes, slices, scales, accumulator types, rounding points and auxiliary outputs. Disabling regions must preserve computation semantics. Keep side effects such as cache writes and communication at traceable model call boundaries.
3. **Fusion combines full operators.** A single trusted region can be directly passed to the backend. Cross-operator reuse existing `@fuse`, Context, and Driver, identifying candidates based on `op_kind`, operand dependencies, shared inputs, external consumers, and closure. Prohibit entering trusted composite operator internals to rebuild formulas instruction by instruction. Preserve original members and attributes, and when declining, only narrow the scope between independently executable original calls.
4. **Backend validation and selection.** Matching topology generates candidates only. The backend checks actual semantics and parameter binding. Schedule determines supported axes, shapes, layouts, types, and devices. Lowering validates physical constraints. Do not skip semantic validation based solely on kind or topology. If the source is invalid, reprove equivalence or reject according to the next section.

For example, Fill, Matmul, and Bias Add of `aten.addmm.default` are part of a single call. Independent suffixes are available for extraction only when there are additional Add and ReLU operations in the graph. A specific negative case is shown in [Epilogue after contraction](../../aic-fusion/references/examples/contraction.md).

**Validation.** Compare precision and rounding between standalone builds and composite calls. Check results on both sides of the Region switch, outermost count, and absence of nesting. Use the same topology with different reduction axes, slices, or precision to validate the backend correctly distinguishes or rejects. Use additional intermediate users to verify Fusion preserves external results. Verify original call count and side effects after rejection.

## Propagating and validating semantics

Applicable to FX, standalone entry points, internal synthetic graphs, and Poly and Direct. Single operators can be directly passed to the backend. Whether fused or not, the semantic origin remains unchanged.

| Scenario | Handling |
|---|---|
| Controlled Importer provides full semantics, original calls, computation bodies, and bindings remain traceable | Reuse the Region, members, properties, and results from this import. Fusion validates the composition relations. The backend checks parameter roles, ABI, and implementation constraints. No need to rebuild the original formula based on statement indices, temporary array counts, or arithmetic instruction lists |
| Missing semantic that affects the result, such as epsilon position, accumulation type, quantization scale axis, or auxiliary outputs | The Importer generates the computational body and necessary attributes from the same group of validated parameters. Combinations retain sub-member information. Downstream cannot guess based on model name, shape, or default values |
| IR rewritten, source invalid, only external IR or handwritten label | Invalidate old proof. Re-import, verify structural equivalence, or use generic analysis to prove required semantics. Reject specialized candidates when unable to prove. Separate kind, origin, and attributes cannot authorize binding |
| General IR Recognition or Physical Implementation Analysis | Allow analysis of reduction, access mapping, dependencies, aliasing, layout, alignment, and resources. Preserve necessary low-level checks when proving general contraction or validating vector memory access legality |

**Review Matcher checks categorically.** Classify single-operator formulas and numeric variants under Importer, member relationships and external visibility under Fusion, and parameter order, hardware, scheduling, and resource limits under the backend. Each removed check should clearly indicate which trusted contract or validation takes over. When external IR still depends on original validations, retain the entry point's guards first.

**Negative cases.** Hold shape and kind fixed. Change one rounding step, epsilon placement or scale access and check that the implementation selects the correct variant or declines. Add an external reader of an intermediate and verify that the scope shrinks or fusion is rejected. Vary input order, layout or device independently and check rebinding, reselection or rejection. After a semantics-preserving rewrite, refresh provenance and verify that selection is independent of temporary numbering. Preserve the original call on rejection and never replay a call after launch.

## 1. Interfaces between stages

| Stage | Input → Output | Downstream Dependencies | Rejection and Fallback |
|---|---|---|---|
| Importer | FX overload and arguments → full Linalg and output information | Each output has a concrete computational source. Preserve high-level semantics, initial values, precision, and side effect boundaries. Labels are used only for auxiliary identification. | When unable to express, handle rejection at the entry point to avoid losing visible outputs. |
| Fusion | Original operators and their dependencies → logical candidates | Member order, external results, original boundaries, and side effects are traceable. | Rejected combinations do not occupy members, preserving valid small ranges and original calls. |
| Problem | Verified single operator or fused semantics, operands, and external constraints → logical issues | Dimensions, input/output types, accumulation precision, and visible semantics are clear. Maintain external parameter order, distinguish logical axes from physical layout. | Reject the match if semantics or shape do not meet the entry criteria. Prohibit silent precision changes. |
| Schedule | Problem, device and call constraints → candidates and selected strategy | Specify tiling, parallel mapping, pipelines and work distribution. Respect workspace permissions and explicit settings. | Automatic selection can try other candidates. Report invalid explicit configurations according to the caller's contract. |
| Lowering | Problem and selected Schedule → Backend and BackendPlan | Binding instruction mechanism, checking supported types, geometry, synchronization, and resource limits. Retain conditions that still need to be checked at emission or binding. | Reject candidate if not implementable. Decision to retry is made by the selector. |
| [BackendPlan](backend-plan.md) | Validated physical plan → Constraints consumable by Codegen | Specifies axis mapping, memory layout, thread responsibilities, and resource requirements. Backend fields can vary. | Stop emitting when necessary conditions are missing to avoid implicit fallback to another strategy. |
| [Codegen](codegen.md#emission-and-artifact-requirements) | Plan, arrays, and optional epilogue → Kernel or KernelSpec | Generate components by composing the plan. The product, together with the plan, determines the actual symbols, body, and launch information, preserving argument order, outputs, scalars, and additional buffers. Explicitly capture the actual absorbed initialization and epilogue. | When alignment, tail blocks, or epilogue are not supported, fallback to the caller to narrow the fusion scope or replace the candidate. |
| Executable (e.g., GpuProgram) | A group of kernels and their dependencies → bindable execution | Specifies launch order, output mapping, aliasing, and workspace lifetime. Accounts for padding, reduction, clipping, and necessary synchronization. | Falls back to an executable plan with side effects when memory or dependency constraints are not met. |
| Runtime | Program, device, actual tensors and streams → outputs and state changes | Compile and load artifacts, then bind addresses and temporaries. On each reuse of a public callable, valid upstream guards or binding checks must cover input and external output counts, devices, types, shapes, layouts, alignment and required alias constraints. Check communication addresses, workspace capacity and cache keys for this call. Follow the [Runtime contract](runtime.md) for module, context and stream compatibility, isolation of concurrent arguments and resource lifetimes across streams and graph replays. | Fall back before launch if the contract permits it. Never retry the whole call after state writes or communication begin. Propagate execution errors. |

### Passing compute regions between stages

Before generalization, [read_linalg](../../../../aic/targets/nvgpu/linalg.py) selects candidates without mutating the graph. After extraction, [group_operators](../../../../aic/fusion/driver.py) builds a hierarchical view. `core.linalg.Program` holds statements, arrays and optional groups. `ComputeGroup.children` preserves original groups and `members` records kind and origin. `GpuProgram` handles binding and execution. See [fusion rules](../../aic-fusion/references/iteration.md) for candidate coordinates and conflicts.

- The body of the computation is saved once. After extraction, continue using Stmt and Array, and update or invalidate related groups when rewriting statements. The original structure matching can still proceed even when there are no labels.
- Region's yield determines visibility of results between groups. Check external consumers, aliasing, and function return order to prevent internal results from being promoted to function outputs.
- `@lower(..., op_kind=..., semantics=...)` provides string semantic attributes. For example, Hadamard's `aic.rounding` indicates BF16 or FP32. Reuse or re-validate the computational semantics based on the source conditions. Verify the SSA data flow when combining. Logical groups retain the original subgroup and member sources.
- [Implementation Registration](../../../../aic/core/implementations.py) buckets by `(kind, backend, route)`, prioritizing smaller numbers first, and using registration order for ties. Candidates perform validation and binding, returning a callable or `None`. Exceptions propagate directly. A single Region covering all statements can look up the table. Each operator candidate must validate full inputs, outputs, and computation semantics. Fusion candidates also check the source of the selected members. Optional `supports` checks capabilities, `admit` checks benefits. Exact kind prioritizes over generic candidates in the same route. `exact=True` disables generic candidates. Matmul structure matching and GPU generic mapping are registered in `direct` and `poly` respectively. Current Indexer uses `direct`. K cache uses `paged_store`. Library fallback is not registered.
- Explicit library calls remain in existing Callables or FX partitions. Direct can still return the entire Callable. Generated kernels reuse existing parameter bindings, temporary variables, and execution streams.

### Group primitives by mathematical semantics

When adding existing ATen semantics, directly register the corresponding overload. The framework holds the original call, schema, and fake. AIC only binds the accurate overload or internal pure function in `aic/importer/`. Reference implementations and mock framework calls for independent testing are located in `tests/ops/framework/`. Reuse common computations from `norm.py`, `rope.py`, `transform.py`, and `quant.py`. Share the Linalg body among entries that differ only in precision, parameters, or return structure, and validate their numerical contracts separately. The model Module is responsible for composition, external state, and original call boundaries.

### The original call defines the fallback boundary

Identify the owner of the original callable and list its ordered results, external consumers and first operation that cannot safely be repeated. Verify that the original graph or caller can still execute the complete call.

| Boundary | Handling when not taken |
|---|---|
| Multiple independent nodes of regular FX | Try other full calls or supported suffixes from the original graph. Keep `gm.forward` when no replacement is made. Whether to reselect is determined by [current entry](dispatch.md#4-where-a-path-can-decline-and-how-to-verify-it) |
| Single composite operator or fused framework call | Preserve the original ABI. The synthetic graph exists only for compilation. Its internal operations have no separate fallback. When fallback is allowed, the owner runs the original call once. For example, never split addmm into mm and add library calls. |
| Stateful modules or communication calls | Complete all eligibility and resource preparation for this atomic call before the first write or launch of communication. Decisions across different ranks must be compatible. Exceptions from already launched parts propagate upward, and replay is prohibited |
| Strict mode or independent entry without original implementation | Adhere to interface conventions, clearly return miss or error. Dangerous addresses, user explicit configuration errors, and execution errors cannot be treated as ordinary mismatches. |

Use branch counts, state copies, and device events to validate takeover and rejection. Check [module validation](../../aic-module/references/validation.md) when involving streams, workspaces, or shared state. The enable scope of new candidates is determined by [common validation](validation.md).

### Logical contracts and implementation boundaries

Trace each field's origin, reader, and whether it affects the caller's observable result according to [Problem directory ownership](../SKILL.md#problem-ownership). Responsibilities are divided by scenario. See [source code index](files.md) for related files.

| Scenario | Problem Retained | Implementation Responsibility |
|---|---|---|
| Sharding and Layout | mHC Pre input existing splits, HCA Partial output shape using tiles, GroupQuant visible scale stride, cache page format | Schedule selects internal Split-K and tiling. Lowering verifies physical coverage and alignment |
| Projection | MLP, HCA, MLA respectively maintain roles, geometry, quantization, and output order. Enforce gate geometry with explicit ownership, avoid relying on default field values. Distinguish between q_b and gate, local Down and DownAllReduce for same shape | Verify type checks in Matcher, Schedule, Binding, and emitter. MLA tail must not enter HCA path. Share backend templates only when physical implementation is identical |
| SiTU | Group semantics, activation precision, and optional outputs. Check the source of 3584, and only fixed model contracts retain this width | Implementation limitations of 1–8 rows are checked by SM100 eligibility. Problem does not import PolyUnsupported, and the caller converts and rejects according to the original agreement, retaining pre-launch checks |
| Push and DownAllReduce | Communication scale, payload type and quantity, visible communication behavior | SM100 Schedule checks Push, broadcast, and cross-GPU Down TP4 eligibility. Workspace provides capacity and counter constraints. Lowering unifies computation vector, emission unit, and slot layout, reusing the same formula between allocator and generator. Maintain epoch progression and double buffering protocol |
| HC Tail and mHC Communication | Expected input order, shape, type, and computation options | Binding entry checks actual Tensor, count, device, and dtype. Module reuses address range validation with backend binding, covering alignment, overflow, capacity, and overlap |

Reject matches when the logical contract is invalid. If the problem is outside the target's capabilities, handle it according to the candidate rules, preserving explicit configuration errors and the original call fallback semantics. Prohibit relaxing checks, silently changing precision, or replaying after launch.

## 2. Constraints across stages

- **Dialect** defines the type, operands, and attributes of a single instruction. Memory access, computation, and synchronization organization belong to [Codegen](codegen.md).
- **Fusion** can occur at the graph, scheduling, or emission boundary. The original statement can only be deleted if the backend explicitly takes ownership of the corresponding semantics and other consumers are safe. See [Candidate and Implementation Check](../../aic-fusion/references/iteration.md).
- **Module** composes programs and library calls, handling weights, caches, execution streams, and communication order. It verifies numerical values, return structures, and visible side effects when directly calling libraries. See [Execution Unit and Binding](module.md).
- **Schedule** is organized according to [target architecture and reuse scope](../SKILL.md#schedule-ownership). If two entries with the same shape require different strategies, explicitly define the roles, precision, layout, or communication constraints that influence the choice and verify that both can be correctly dispatched. Do not infer model semantics based on call stack or Module instance.
- **Lowering** verifies known static conditions for [each entry point and multi-kernel plan](lowering.md) and identifies the conditions that still need verification at device binding time.
- **Caching** distinguishes cache keys based on device, shape, type, layout, and configuration that affect selection or generation. Objects with address or stream binding must check reuse conditions. Warm up is required before capture.

## 3. Verification

From the entry point, find one matching case and one rejected case. Trace the actual selected plan, generated launch parameters, and final output. Distinguish between candidates considered, compilation success, and actual execution. Check the path taken after rejection and whether the state is updated exactly once. Refer to [Matmul backend](../../aic-operator/references/examples/matmul/backend.md) and [validation guidelines](rules.md).
