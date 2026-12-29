# Extending and maintaining Codegen

**Organize generators by operator family, adapt them at entry points and extend backends by execution mechanism.** Members of a family share the problem description and main computation structure. Several elementwise operators can share a generator. A single Matmul can support SIMT, mma.sync and tcgen05 backends.

Paths are relative to `aic/`. The following uses `N/` to denote `core/codegen/nvgpu/`. Start from the [actual call entry point](dispatch.md) to confirm the inputs and required outputs for the caller. Distinguish between intra-family compilation and target program orchestration according to the [directory layout](source-layout.md). Sections 1–3 are for selecting extension points and organizing code. Section 4 shows a complete example. Sections 5–6 are for checking IR, synchronization, and result validation.

When multiple callers require the same optimization, first check the [reusable computation and instruction sequence](#reusing-optimized-components) to determine the extraction scope.

Optimize GPU kernels by locating changes according to the [kernel design and source code](../../aic-kernel-optimize/references/codegen.md). Estimate resource usage before selecting candidates and validate with the [actual instructions and execution](../../aic-kernel-optimize/references/profiling.md) after generation. Handwritten instructions in microbenchmarks are for isolation and measurement only.

## Inspect the generation path

When adding, extending, or optimizing an operator, trace to the actual emission function and first confirm whether the same family of code generators has already covered it. Reuse directly when only formulas are added, and verify the generated output against the execution path. When extension is needed, consolidate duplicated emission logic into existing components. Do not copy the entire generator and only modify constants.

**Mandatory checks before submission.** Trace each generator in the final diff, including unchanged emission paths reused by importer-only fixes. Construct instructions with the shared Builder and dialect operations. Never handwrite SSA, concatenate MLIR instructions or substitute PTX for an equivalent existing operation. Check equivalence in the actual target code, including precision, rounding, memory access and synchronization. If the compiler cannot preserve a required hardware instruction, supply a matched compilation comparison. Claims about performance differences also require measurements. For retained inline assembly, record each instruction, the corresponding gap in dialect support and the validation cases. Passing functional or performance tests cannot replace this review.

- `python3 scripts/check_codegen.py --staged` checks the staged version. `--range BASE HEAD` checks the commit differences. Both scan the full Python files changed in `aic/core/codegen/` and `aic/targets/`.
- Check unchanged shared generators separately with `python3 scripts/check_codegen.py --files PATH...`. Static checks cover common text construction patterns and griddepcontrol. Manually verify other PTX equivalence claims, dynamic construction and actual emission paths. Record each result. Do not approve a review with missing checks.

Follow the [Codegen specific validation](rules.md#codegen-validation) to check precision, layout, synchronization, and PDL. Record the affected callers, generated artifacts, actual launches, and errors according to the [generation path and shared regression](validation.md#code-generation-and-shared-regression-tests).

## 1. Which layer needs to change for a new operator?

| Differences from existing implementations | Priority modification | Reference |
|---|---|---|
| Only add scalar formulas, iteration domain and access patterns are already supported | The importer expresses semantics, validating the generic generator can handle all instructions | `importer/unary.py`'s abs, log share `N/generic/elementwise.py` |
| The computation method remains the same, but the candidate order, tiling, or pipeline stages are modified | Extend the candidate and selection rules in `sched/` to reuse the original plan and template | `sched/nvgpu/common/group_quant.py` |
| Add layout or vector width, original template can express | During lowering, validate actual strides, alignment, and tail conditions, and pass determined access patterns to the template | `N/generic/elementwise_lowering.py`, `N/generic/broadcast.py` |
| Add data flow or instruction mechanism within the same compute family | Add plan and emit implementations within the family, with dispatch selection within the family | `N/reduction/{row,column}.py`, `N/matmul/lowering.py` |
| Multiple statements need to be merged | First determine the coverage scope. The whole graph template is matched in ordered fashion, and local fusion retains uncovered statements | `targets/nvgpu/common/operators.py`, `N/templates/group_quant.py`, `N/epilogue/` |
| The existing computation family cannot express new parallel partitioning, synchronization, or multi-kernel dependencies | Start with an independent template. Split into packages based on responsibilities when independent plans, multiple implementations, or multi-stage bindings appear | Sharding and merging in `N/attention/` |

If the caller chooses to call the library, process arguments, state, and fallback according to [module composition](module.md). Add Codegen only for paths with actual generation needs.

## 2. Who owns the entry point?

The newly added AIC self-generated operators are uniformly imported through the Importer and real Linalg.

`importer.registry.lower` maps specific `torch.ops` overloads to FX import functions. After import, the graph can be fused, split, or reordered. The backend selects an implementation based on matched computations, targets, and scheduling. When adding a new overload, check existing generators first to cover it, avoiding maintaining a separate one-to-one mapping from operator names to CUDA kernels.

| Current entry point | Access location | Output and boundary |
|---|---|---|
| Poly graph internal statements and local fusion | Call `targets.nvgpu.poly.map_group → map_stmt` to invoke the entry point of the computation family | The graph adaptation layer returns a [KernelSpec](../../../../aic/core/codegen/nvgpu/spec.py). Only eliminate the actual handled initialization, epilogue, or normalization statements. |
| Poly whole graph single-kernel template | [build_gpu_module](../../../../aic/targets/nvgpu/poly.py) calls `_whole_graph` and imports the corresponding generator if it matches | Returns a module composed of a single spec after the first successful generation. Must cover all visible outputs. |
| Dedicated multi-kernel program | For example, `bind_attention` in `targets/nvgpu/poly.py` is dispatched to `targets/nvgpu/attention/program.py` before general mapping | `AttnProgram` organizes the main kernel and merged kernel, `AttentionRuntime` handles binding. |
| Whole Graph Direct | `targets/nvgpu/direct.py` selects registered implementations with full coverage, `targets/nvgpu/matmul/direct.py` checks contraction and output binding | For example, independent mm generates `MatmulProgram`, which is bound by runtime as a callable object. |
| Explicit module binding | `module/mla/rms512.py` is requested by `module/mla/mla_decode.py` to call `mla_knorm`, implemented by the registration in `targets/nvgpu/sm100/mla/decode.py` which invokes `lower_rms512` and `emit_rms512` | Check the original semantic import, registration key, and intra-family emission entry points |

**Extending dispatch.** Keep the entry point responsible for match order, calls and fallback. Select new variants within the family to avoid top-level checks for each shape, chip and instruction. Follow the caller to reuse physical plans and checks in `lowering.py` or `*_lowering.py` under `core/codegen/nvgpu/sm100/<family>/`. Target selection, work distribution and cost models live in `sched/nvgpu/sm100/`.

### Managing a growing set of single-kernel graph templates

Current `_whole_graph` checks Postmix, RoPE, and Split TopK in sequence, then selects between the Embedding or no-capture template based on capture status. If a match is found, the emitter is loaded as needed. Unmatched captures are rejected directly. When there is no capture, it checks GroupQuant, mHC Post, mHC Pre, and HC Head in sequence. When adding new templates, preserve the matching order and delay loading.

- **Each item corresponds to a recognizable computation pattern.** Each item provides a stable name, a matching function, and a generation entry point. Fusion patterns are determined by `fusion/`, and the full graph adapter validates the complete call and argument order. Multiple patterns may share a generation entry point. Different hardware or tiling variants are selected within the computation family.
- **Order is explicitly visible.** Check for name uniqueness during initialization. When patterns overlap, explicitly specify which one is tried first. Use the same graph for testing priority to avoid dependency on Python module import order.
- **Distinguish between misses and rejections.** Irrelevant graphs return `None` and proceed to the next match. When a generator rejects after a hit, the current entry does not automatically attempt the next template. Explicitly reject when unable to take over all visible outputs. See [fusion coverage conditions](../../aic-fusion/references/iteration.md) for details.

## 3. Organizing a compute family

Follow the [logical contract and implementation boundary](contracts.md#logical-contracts-and-implementation-boundaries) to distinguish between caller-visible layouts and kernel internal layouts. The generator consumes the selected strategy and physical plan. It is prohibited from backfilling thread mappings, communication slots, addresses, or launch parameters into Problem.

```text
Extract semantics from Linalg → Problem + Options + Target + operand constraints
                              ↓
                 Schedule ranks candidates
                              ↓
              Lowering validates candidates → Plan
                              ↓
                Emit → Dialect → Kernel
                  ┌───────────┴───────────┐
             In-graph KernelSpec        Standalone program or wrapper
                  └───────────┬───────────┘
                      Runtime binds and launches
```

Follow the [phase contract](contracts.md) to unify the handoff of information. The table below provides suggestions for splitting the new implementation. A simple template can be completed within the same file. Existing backends retain their respective function signatures.

| Responsibility | Suggested Location | Interface Agreement |
|---|---|---|
| Adaptation and Compilation | Family `poly.py`, `compiler.py`, or `N/templates/<op>.py` | Extract problems and operands from Linalg, combine with call constraints, invoke scheduling and lowering. Preserve argument order and output mapping. |
| Physical plan | `lowering.py` or `N/generic/<op>_lowering.py` | Check target capabilities, layout, resources and synchronization constraints. Return a plan ready for emission or a specific reason for rejection. |
| Kernel generation | `emit_*` functions or family-specific mechanisms | Consume the plan and binding information to generate memory accesses, computations, synchronization, and write-back. Prohibit reselecting types, directly or indirectly reading tuning switches, or allocating device buffers during emission. |
| Kernel artifacts | Maintain family-specific artifacts alongside the generator. NVGPU defines shared `KernelSpec` and `kernel_symbol` in `N/spec.py`. | Together the kernel and plan should determine the symbol, body, argument order, grid, block, dynamic shared memory and additional descriptors. Avoid importing artifact definitions from Poly orchestration. |
| Programs and bindings | Place in `targets/<target>/` according to the [source layout](source-layout.md) | The program manages workspaces, launch order and dependencies. Runtime binds resources and launches kernels. |

Read the effective fields from the [physical plan](backend-plan.md) without modifying them. Never silently switch strategies during emission. See [Lowering ownership](lowering.md) for plan locations and one-way dependencies. The generator and launcher binding should share layout calculations to avoid duplicate formulas for offsets and capacity.

**Component ownership.** Place components in the smallest scope that covers their real users. Dependencies flow from the caller to the shared mechanism.

| Reuse scope | Ownership |
|---|---|
| Single template or instruction backend | Left in current template or corresponding backend directory |
| Multiple implementations of the same computation family | Family-specific mechanism files or existing common directory, for example `N/matmul/common/` |
| Cross-component reuse within a specific architecture | Corresponding architecture's compute family or mechanism file, for example `N/sm100/tcgen05_gemm_ops.py` |
| Cross-family generic NVIDIA operations | `N/common/` |
| Cross-target generic construction tools | `core/codegen/`, e.g., layout and packing |
| Single instruction and its properties | `core/dialects/` |

Keep split-KV planning and emission entry points in `N/attention/`. Preserve the existing kernel implementation in `N/sm80/mla.py`. Both the main and combine kernels use the target bound in the plan.

### Reusing optimized components

**First compare the actual generated paths.** Find the common instruction sequence from the independent, fused, and optimized entry points. Connect directly when applicable components are available. Extract an emission function that independently describes inputs, outputs, and execution conditions when multiple real callers share the same mechanism. Avoid copying templates by operator name or per dimension group.

| Discrepancy between callers | Reuse method |
|---|---|
| Only tiling, unrolling, or pipeline stages differ | Reuse the same template, selected by Schedule, validated and fixed by Lowering |
| Load and compute are the same, writeback, quantization, or communication differ | Share computation body, deliver accumulator or available buffer view, respectively followed by epilogue |
| Only local instruction sequence matches | Share address computation, layout conversion, reduction, packing, or synchronization primitives, and organize the rest of the pipeline separately |
| Producers, consumers, synchronization protocol, and resource lifetime are the same | Full pipeline can be shared, clear entry conditions, completion signals, and resource state after exit |
| Shared implementation changes precision, synchronization semantics, or harms specific path performance | Retain the path's dedicated implementation, record differences and evidence |

- **Compilation-time composition.** Shared functions are generated by the caller's Builder within the current kernel. Static differences are passed as validated plan fields or compile-time parameters, preserving specialization and fusion opportunities. Instruction scheduling, local loop unrolling, register reuse, and elimination of redundant address computations are allowed within plan constraints. Optimizations that change division of labor, layout, resource constraints, or synchronization protocols must revert to Schedule and Lowering.
- **Clarify component contracts.** Use function signatures and necessary local comments to specify types, rounding, address units and alignment, lane layout, participating threads, tail block handling, and return values. For asynchronous operations, clearly define who initiates, waits, and releases, and when buffer reuse or release is allowed. Only share consistent or statically specialized parts, allowing tightly coupled steps to remain.
- **Validate each caller.** Never introduce extra launches, device branches, synchronization, conversions, data movement or global intermediate buffers solely to share code. When reuse affects instruction selection, register pressure or the critical path, follow the [validation requirements](rules.md#codegen-validation). If performance regresses repeatedly, narrow the shared scope or keep a dedicated implementation for that caller. Retain the current preferred path when evidence is insufficient.

| Existing implementation | Shareable optimizations | Differences retained by the caller |
|---|---|---|
| [Indexer K/Q](../../../../aic/core/codegen/nvgpu/common/indexer.py) | Rotation, Hadamard, and E4M3 Packing | Specify rounding with compile-time parameter `round_bf16`, handle cache address and weight output separately |
| [GroupQuant and Postmix](../../../../aic/core/codegen/nvgpu/common/ue8m0.py) | Grouped max, exp, and pairwise encoding | Each receives a reduction offset sequence, preserving input layout and scale writeback layout |
| [Normal Projection, Gating, and VC Gather](../../../../aic/core/codegen/nvgpu/sm100/mla/bmm.py) | `bmm_tile` delivers FP32 accumulators | Each handles rotation, epilogue fusion, or cross-GPU collection |
| [OneShot and Down](../../../../aic/core/codegen/nvgpu/sm100/communication/multicast.py) | Operation that receives a vector and updates a counter | Caller controls the timing of publication, the order of waiting, and slot addressing |

Tiling specialization is also a form of reuse. For example, the [single CTA FP8 main loop](../../../../aic/core/codegen/nvgpu/matmul/tcgen05/fp8.py) can use `(BM, BN, BK) = (128, 128, 128)` to handle different `(M, N, K)`. Identical dimensions alone are not enough to reuse the entire pipeline. If precision, descriptors, or synchronization ranges differ, only the [relevant TCGen05 operations](../../../../aic/core/codegen/nvgpu/sm100/tcgen05_gemm_ops.py) can be shared.

### Emission and artifact requirements

Pass the product to [Runtime](runtime.md#2-artifacts-and-bindings) so it can determine static launch requirements, dynamic parameter locations, output initialization prerequisites, and workspace needs based on the plan. The generator does not hold mutable parameter slots for this call. Runtime fills in addresses and descriptors as agreed, preserving the selected hardware mechanisms.

Determine boundaries based on actual responsibilities. The compiler entry point may parse options and organize candidates before planning. Upon emission, the following constraints apply simultaneously to the generator, shared utility functions, callbacks, and fused writebacks.

1. **Fix effective values.** Given identical targets, plans, operand bindings, symbols and explicit compilation conditions, emission must produce consistent instruction semantics, access layouts and launch requirements. Use the plan or validated bindings for vector width, floating-point options, pipeline and partition decisions. Derive values only when these inputs determine them uniquely. If a legacy interface repeats fixed fields, check consistency before kernel construction. Never silently override them.
2. **Verify argument validity first.** Trace public constructors, in-graph calls, standalone calls, tuning and direct binding to the first Builder. Check element types, shapes, strides, offsets, accessible ranges, alignment and extra arguments against actual accesses. Preserve legal transpose, batch, slice and fused views. Internal interfaces may reuse upstream proofs. When they take additional raw operands, they must check any new constraints. Pass runtime-only conditions along as specified in the [stage contracts](contracts.md).
3. **Keep artifacts complete.** The artifact and plan must uniquely determine the symbol and argument order for each stage. Share this information across descriptor patching, module lookup, tuning and launch. Fixed naming conventions are fine. Propagate custom names through binding when supported. Prefer Builder and dialect attributes for cluster, thread and register constraints. If generated PTX needs patching, verify final attributes and parameters per entry point. Reject missing, duplicate or conflicting values before loading.
4. **Maintain unidirectional dependencies.** The compiler adapter calls the backend within the family. The generator depends on shared mechanisms and dialects. Prohibit emitting implementations of reverse calls for model matching, candidate selection, or device binding to complete the plan. Simple templates can be implemented in phases within the same file.

### Memory access and PTX

Schedule selects memory access strategies. Lowering binds the strategy to accesses by combining operand mappings, strides, broadcasting, and reuse. The absence of reductions, tags, or shared memory in the graph does not prove an input is read once. Codegen emits using the selected plan. Program and Runtime do not infer cache hints. Prefer reusing existing plans and access descriptions.

Current `AIC_LD_HINT=0` disables per-element streaming load hints. `ElementwiseSchedule` is a fixed switch. `ElementwisePlan.streaming_params` stores parameter indices computed in the order of per-kernel arguments. During broadcast checking, missing outer axes, zero strides, and cross-statement reuse are simultaneously covered. `finalize_kernels` locates instructions by symbol and parameter source after downgrading.

Do not replace all occurrences of the same PTX instruction within a module. When processing after fallback, Codegen must check existing modifiers against the entry, parameters, or explicitly selected load based on the output. If optional hints cannot safely locate the load, retain the original load. Reject the load before processing if required parameter layouts are missing or conflicting.

## 4. Trace a single-kernel graph template with GroupQuant

[Importer](../../../../aic/importer/quant.py) uses Linalg to express grouped reduction, encoding, and scale computation in `_quantize_groups`. [Whole-graph entry](../../../../aic/targets/nvgpu/poly.py) calls `match_group_quant` in a template sequence without external captures. Along [GroupQuant template](../../../../aic/core/codegen/nvgpu/templates/group_quant.py), distinguish `gen_*` for organized compilation and `emit_*` for scheduled emission.

```python
def gen_group_quant(prog, match: GroupQuantMatch, idx=0, *, chip=None):
    schedule = group_quant_schedule(match.problem, sm100=NvidiaTarget(resolve_chip(chip)).is_sm100)
    plan = lower_group_quant(match, schedule)
    spec = emit_group_quant(prog, idx, match.source, match.codes, match.scales, plan)
    prog.arrays[:] = spec.arrays
    return spec
```

1. [Whole graph validation](../../../../aic/targets/nvgpu/common/operators.py) uses `gquant:` to mark candidates. Irrelevant graphs return `None`. When marked, `_prove` checks one input and two ordered outputs, reusing valid selection proofs or re-importing and comparing computations. If proof fails, reject.
2. [Schedule](../../../../aic/sched/nvgpu/common/group_quant.py) selects the number of warps per CTA, PDL, and prefetch hints. [Lowering](../../../../aic/core/codegen/nvgpu/generic/group_quant_lowering.py) verifies layout, alignment, and warp count, fixes effective prefetch distance, stride, and launch geometry.
3. `emit_group_quant` and [Postmix](../../../../aic/core/codegen/nvgpu/sm100/postmix.py) share `group_max`, `exponent`, and `encode_pairs`. Both receive reduction offsets `(4, 2, 1)` and `(1, 2)` respectively, handling memory accesses and writebacks separately. After full graph generation succeeds, `gen_group_quant` retains only inputs, FP8 encoded data, and packed scale arrays, avoiding device buffer allocation for logical intermediate results.
4. In the [regression case](../../../../tests/codegen/test_group_quant.py), `[7, 3584]` needs `7 × (3584 / 512) = 49` warps. The default of 7 warps per CTA launches 7 CTAs. With 4 warps per CTA, 13 CTAs launch and only 1 warp in the final CTA handles valid data. Also test invalid layouts, actual kernel names, both outputs and the scale stride.

Other organization approaches are shown in [Reduction Graph Adaptation](../../../../aic/core/codegen/nvgpu/reduction/poly.py) and [Matmul Multi-Backend Architecture](../../aic-operator/references/examples/matmul/backend.md). The former wraps `ReductionKernel` into `KernelSpec`. The latter shows how graph internal and standalone calls reuse backends.

## 5. IR construction and synchronization

When extending dialect operations or modifying shared build logic, check the interface and generated results against the [Dialect and IR Builder Contract](dialect.md). When using existing operations, verify the caller's type, instructions, and synchronization requirements as described below.

Import definitions directly from their usage location. Use module namespace when there are many call sites, for example, `from aic.core.codegen.nvgpu.sm100 import tcgen05_gemm_ops as tcgen05`.
Move internal functions and synchronously update their calls, tests, and registrations. Keep promised interfaces external and avoid adding layers of transitive exports for internal migrations.

### Types and instructions

Use the `if_`, `for_`, `while_` and other callback entry points of the shared Builder. The Builder automatically names and restores the insertion point. The constant pool and function body share the same naming scope, following [naming and scope lifetime](dialect.md#naming-and-region-lifetimes).

- Prefer `dialect.op(builder, operands..., dtype)`. Use existing names from `dtypes`, such as `vector(32, int32)`, `llvm_struct(float32, count=4)`, etc., to construct types. Keep constant pool entries like `b.index`, `b.i32`. Pass integers directly for integer operations when literal values are acceptable.
- Infer the integer source type from `Value.ty`. For identical types, `arith.cast(b, x, int32)` returns the original value. Conversions to and from index use index_cast. Widening defaults to zero extension and narrowing truncates. Pass `src=` explicitly for untyped SSA. Use `arith.extsi` for sign extension, `arith.bitcast` or `llvm.bitcast` for bit reinterpretation and the appropriate numerical conversion instructions for floating-point values.
- Coordinates in `gpu` usually have index type. NVVM special registers retain their native types. Check the widths consumers require for TMA coordinates, shared memory addresses and global pointers. Reuse a cast only where it dominates all uses and its value is invariant. Avoid caching SSA values across unrelated branches or loop iterations.
- Compare using `ICmp`. Contrast NVVM attributes against the fixed version of `NVVMOps.td` and `NVVMEnums.td`. Distinguish `CTAGroup`, `SharedSpace`, and `MemScopeKind`. For example, `nvvm.fence_proxy(b, nvvm.ProxyKind.ASYNC_SHARED, space=nvvm.SharedSpace.SHARED_CTA)`. Preserve assembly, symbol names, and literal text. Avoid global string replacement.
- Name complex nested operations based on address, offset, descriptor, or predicate semantics. Local lambdas with mere abbreviation can be directly expanded. Functions that express complete hardware operations or maintain invariants should be retained.

```python
row0 = arith.muli(b, b.block_y_index(), 128, index)
row0_i32 = arith.cast(b, row0, int32)
leader = arith.cmpi(b, ICmp.EQ, tid, 0, index)

# Read one accumulator tile and wait before consuming the result.
vals = nvvm.tcgen05_ld(b, ptr, nvvm.Tcgen05LdStShape.SHAPE_32X32B, vector(32, int32))
nvvm.tcgen05_wait(b, nvvm.Tcgen05WaitKind.LOAD)
```

### Checks before extracting a shared operation

1. Confirm shared boundaries according to [modular reuse](#reusing-optimized-components). Check read-write dependencies across components along the actual emission order, especially first accumulation, last consumption, and buffer reuse.
2. For SM100, reuse descriptor encoding, TMEM allocation and deallocation, accumulator reads, and writebacks. Retain single CTA prefill, dual CTA persistent scheduling with cluster synchronization. Batch emit TMEM loads and wait uniformly, maintaining wait before writeback buffer reuse, proxy barriers, participating thread count, leader, and commit order.
3. TMA producers and MMA consumers share a static K group. Check the actual transmitted bytes, barrier parity, first accumulation flag, slot reuse submission, and final completion signal. Distinguish between Python unrolling and runtime loops, focusing on IR size and generation time.
4. Check standalone and fused subgraphs along the actual path. ISL candidates and dedicated strategies can share lowering, based on the selected schedule and backend capabilities. Verify swap_ab, cluster axis mappings, Split-K workspace and reduction, padding, tail blocks, and epilogue support. Maintain original rejection and fallback conditions. Vectorization must check continuity, alignment, and tail safety, covering automatic fallback and `AIC_VEC=0`.

## 6. Validating an extension

Record the following content in the change log or corresponding operator family documentation. The file location is maintained at [source index](files.md). Test commands are available at [validation guidelines](rules.md).

| Problem | Recheckable Evidence |
|---|---|
| Which path supports which inputs? | Caller, match scope, target device, shape, type, layout, precision, and aliasing constraints. Distinguish independent calls, intra-graph calls, and fusion. |
| What was actually compiled and executed? | Representative input Schedule, Plan, IR, launch parameters, and profiler kernel names. Multi-kernel programs list all launches and workspaces. |
| What happens when not supported? | Provide examples for match and decline cases. Validate which layer retries, fallbacks, or errors. Avoid full replay when writing existing state or communicating. |
| Is it worth enabling by default? | Check all outputs and visible side effects against the reference. Compare with existing implementations or library baselines under the same conditions, including necessary transformations, auxiliary kernels, and synchronization. Re-test affected existing operators when updating the shared generator. |
