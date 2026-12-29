# Lowering ownership and validation

## Determining ownership

First list the real callers, including intra-graph, standalone programs, optimization, and direct binding entry points. Identify the common physical contracts and decide the file location. The following paths are relative to `aic/core/codegen/nvgpu/`.

| Reuse scope | Recommended location |
|---|---|
| Common CUDA constraints for multiple compute generations | `common/` |
| Independent generic operator | `generic/<op>_lowering.py` |
| Operator family common plan and layout | `<family>/lowering.py`, family internal `common/`, or a file describing the specific mechanism |
| Backend-specific mechanisms | `<family>/<backend>/` |
| Single-architecture cross-component shared computation family | `<arch>/<family>/` |
| Component-specific computation combinations for a single architecture | `<arch>/<module>/` |

Keep plans, generators and private helpers close to their operator family. Dispatch depends on backends and consumers depend on shared mechanisms. Put shared checks where both dispatch and the backend can import them. Avoid lazy imports that hide cycles. Name storage shared across precisions after its physical mechanism. Keep each precision independent of the others' private code. Shared layers must never depend on component-private implementations. Simple templates may share a file. Split packages only for independent responsibilities. Remove obsolete entry points during migration without leaving forwarding layers.

## From a candidate to an executable plan

1. Schedule parses external configuration and determines tiling, pipelines and work distribution. Lowering rechecks the selected values and rejects missing required fields. Never reread the environment to switch policies, silently truncate numbers, treat strings as booleans or ignore explicit options. The selector controls automatic retries.
2. Automatic selection, explicit IR, direct binding, and optimization paths must satisfy the same applicability constraints. Shared validated objects are allowed. Reuse eligibility checks when directly receiving original arguments to avoid relying on call order or re-selection for validation.
3. Validate the type and range of discrete fields first, then perform integer division, indexing, and dimension operations. Check axis mapping, full thread group, vector coverage, memory access alignment, offset upper bound, synchronization reachability, shared memory, and workspace according to the backend. Distinguish overlay from reuse based on actual lifetime. Device upper bounds come from the corresponding target.
4. Follow the [physical plan contract](backend-plan.md) to distinguish mandatory options from performance hints and freeze critical fields. BackendPlan supplies the layout, thread roles, synchronization and resources required for emission. The generator, launcher binding and allocator share the plan or a single layout calculation. Choose fields per template. No common base class is required.
5. Before emitting the first kernel in a multi-kernel program, check known cross-kernel constraints on padding, partitioning, reduction, epilogues and temporary storage. For example, divisibility of K by the partition count does not prove that the subsequent reduction supports that count. Apply the restriction only to paths that use the reduction.
6. When the target is missing offline, explicitly validate the scope. After binding actual devices, recheck unproven capabilities and resource conditions. Dynamic conditions such as pointers and residency rate after loading are confirmed by Runtime before launch. After write or communication, adhere to the original call's side-effect boundaries.

Validation is performed according to [engineering inspection](rules.md#lowering-validation). The actual files are based on [source code index](files.md).
