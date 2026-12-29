# Modules, programs and library calls

## 1. Define the unit of execution

| Unit | Held Information | Example |
|---|---|---|
| Kernel | Code and arguments for a single launch, and geometry configuration | GEMM main kernel or reduction kernel |
| Program | A sequence of kernels, binding methods, and temporary space | Split-K main kernel outputs part and reduction kernel writes the final result |
| Module | Cross-computation weight, state, execution flow, and communication dependencies | GateUp → Activation → Down → On-demand AllReduce |

Operator defines mathematical semantics. An operator can launch multiple kernels. A fused kernel can implement multiple operators. When checking performance or side effects, count graph nodes, program calls, and actual launches separately.

## 2. Choose an integration path

Compare the actual call and the final emission. If the combination only sequentially calls, launches existing operators on different CUDA streams, or waits for events, arrange it directly in the Module. If the combination uniformly selects the partitioning of producers and consumers, changes the storage of intermediate values, or generates a dedicated kernel, retain the corresponding compilation path and explain the differences. Emission count being the same may still involve joint scheduling.

For example, a Module can run WoA and Gate concurrently and join their streams before calling WoB. The Module owns the dependencies. If standalone WoB already implements gating and quantization, avoid generating another combined plan for the three calls. Before removing an existing combined path, check the separate operators' semantics, BF16 rounding, reduction order, input range, visible outputs and original fallback. Migrate positive and negative cases and performance baselines. Preserve the framework's full fused-call boundary.

| Known conditions | Entry and checks |
|---|---|
| FX graph has expressible semantics | Check registration, graph modification, and partitioning according to [compilation dispatch](dispatch.md). Direct and Poly share the same real Linalg. |
| The caller already knows the shape and layout | The computation is still expressed via Importer. The caller provides inputs and constraints, and the compiler constructs the problem and plan from Linalg. Existing direct implementations can be compared against address binding, workspace, and replay conditions. |
| If the existing library provides the required semantics | Directly call the library, verify the output structure, precision, aliasing, cache writes, and execution stream. Record the conditions for taking over and fallback. |
| Multi-step computations can be merged | Preserve independent executable combinations. Ensure intermediate values, other consumers, rounding points, and synchronization are still covered according to [fusion rules](../../aic-fusion/references/iteration.md). |

## 3. Assign responsibilities from the call site

| Decision | Layer | Further Validation |
|---|---|---|
| Host call, schema, fake, and external resources | Framework and `aic/integration/` | [FX registration and partitioning](dispatch.md#2-decorator-registration-and-import) |
| Combination order, state owner, workspace, and cross-stream dependencies | `aic/module/` | [Module integration](../../aic-module/references/implementation.md) |
| Compilation semantics, algorithm selection, and physical constraints | Importer, Fusion, Problem, Schedule, and Lowering | [Phase handoff](contracts.md#1-interfaces-between-stages) |
| Program binding, buffering, and launch | Target backend and Runtime | [Runtime guard](runtime.md#3-arguments-and-guards) |

### Lifetime of internal bindings

Deduce the owner, mutable content, and last use of each Tensor, cache, and workspace from the original model's read and write order. Clearly check who can replace storage, change layout, switch streams, or call external code from after validation to before launch. Ensure resources are valid before device access completes during asynchronous execution.

Bindings used only within the current call are consumed in-place by the Module. Results with mutable arguments are not passed to external long-term storage. When cross-stage passing is necessary, specify allowed updates, invalidation conditions, and re-binding locations. Revalidate [arguments and guards](runtime.md#3-arguments-and-guards) when adding new independent entry points, callbacks, concurrent branches, or graph replays.

Fallback principles are described in [original model call determines fallback boundary](contracts.md#the-original-call-defines-the-fallback-boundary). When checking module composition, trace from [MLP and TP4](../../aic-module/references/examples/mlp.md) or [MLA cache write](../../aic-module/references/examples/indexer.md) to the actual call.
