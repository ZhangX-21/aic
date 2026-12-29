# Runtime binding and execution contracts

Trace from the public call object to the actual launch. Indicate which conditions are fixed by the compiler output, which are guaranteed by upper guards, and which may vary on each call. Review reuse with at least one cache hit trace. When existing files contain generation, binding, and launch logic, verify by function responsibility. [CPU runtime](../../../../aic/targets/cpu/runtime.py) and [NVGPU runtime](../../../../aic/targets/nvgpu/runtime.py) are responsible for execution. Codegen defines the physical plan and output.

## 1. Layers and hot paths

| Phase | Work to be completed | Conditions left for the next phase |
|---|---|---|
| Generate | Schedule and Lowering determine execution strategy and resource constraints, Codegen delivers verifiable artifacts | actual devices, addresses, available resources, and execution streams |
| Binding | Compile and load artifacts per Program, validate fixed conditions, prepare functions, static arguments, descriptors, and reusable resources | Still variable arguments, streams, addresses, and workspace ownership |
| Execution | Use valid guards, update dynamic parameters, and submit work in dependency order | Return agreed-upon outputs, maintain async resources and state |

Lazy binding is allowed. On a cache hit, avoid unnecessary recompilation, artifact parsing or rebuilding static arguments. Select existing variants only under validated conditions. Report binding failure to the caller that owns dispatch. The launcher must never recompute tiling, precision or scheduling. The Module manages cross-program dependencies. The launcher does not infer model execution order.

Decide whether to expose independent `bind` and `run` based on actual call requirements. Reuse Tensor metadata obtained during validation when binding to construct cache keys, prepare parameters, and save necessary guards, avoiding re-traversal of the same properties for signature generation. On match, only construct information needed for lookup and validation, avoiding redundant construction of fixed Problem, descriptors, and static parameters.

## 2. Artifacts and bindings

[GPU program](../../../../aic/targets/nvgpu/program.py) retains the direct construction entry point. Graph preprocessing, alignment, and specialized implementation selection are handled by [Poly](../../../../aic/targets/nvgpu/poly.py). `compile_module` accepts explicit compilation targets, output patches, export directories, and an optional load image. `load_kernels` wraps one or more functions into a module and follows the same path. When caching PTX separately, `compile_to_ptx` or `kernels_ptx` can be reused. Module and function handles still need binding to the actual device. When checking [CUDA Driver](../../../../aic/targets/nvgpu/cuda.py), distinguish between parameter structures constructed during binding and pointers and streams that must be refreshed on each launch.

GPU buffer order follows `Program.func_args`. Use `Program.argument_indices()` to look up positions by name, do not construct SSA names from parameter indices. Reshaped views share storage via `Array.storage_root()`. Each entry in `Program.copies` contains a source array and a target parameter name. During binding, resolve both ends to buffer indices. During execution, copy according to the source view shape. During validation, rename function parameters, override temporary variables, multi-level views, direct return of inputs, and multiple outputs with the same shape.

Follow the [emission and product constraints](codegen.md#emission-and-artifact-requirements) to verify the actual symbols, parameter order and passing mode, launch properties, inputs and outputs, and temporary resources for each stage. Independent entry points that allocate new, uninitialized outputs must exclude kernels that read old outputs. Within the graph or optimization path, it must be provable that reusing this kernel is allowed during initialization.

Factories guarantee and bind invariants that can be used directly. For products allowing external construction, replacement, or deserialization, validate consistency before using related fields for the first time. Multi-stage programs must distinguish logical shapes from padded physical strides and check the number, type, capacity, and layout of partitions between producers and consumers. If necessary information is missing, enrich the product contract or narrow the entry point. Do not infer based on parsing the kernel body.

## 3. Arguments and guards

Every reuse of a public entry must ensure the number, device, type, shape, layout, valid alignment, and necessary aliasing constraints of inputs and external outputs. When upper guards cover all arrival paths and remain valid, the internal fast path can be directly used. When there is an independent entry or early dispatch, verify it separately to ensure the source. The preconditions in the calling convention should clearly specify who is responsible for fulfilling them.

The entry is controlled based on the call chain and resource ownership. Underscore naming, lack of package-level export, code generation method, or a single successful test cannot individually prove this.

| Entry point | Guarantee responsibility |
|---|---|
| Public or callable entry point | Establishes a contract for all allowed inputs, covering direct calls, adapters, and cache hits. External mutable conditions are validated by the entry point or explicit verifiable call conventions. |
| Internal controlled entry point | Verify that all arriving paths pass through valid guards. The caller controls the timing and resource allocation from check to usage. Uncovered branches are supplemented with checks or narrowed entry points. |
| Bound execution entry point | Distinguish between immediate consumption and bindable saves. Only reuse guarantees for still valid bindings. Device, stream, workspace usage, and execution errors are handled according to their respective contracts. |

Provide a separated interface only when the actual caller needs cross-stage preparation, deferred execution, or independent reuse. Before narrowing existing interfaces, verify documentation, exports, registrations, adapters, and direct callers, and maintain promised compatibility.

- **Launch immediately**. If there are no operations between binding and launch that could invalidate the validation, and all callers undergo the same check, the internal execution path can directly reuse the check result. Verify intermediate callbacks, concurrent modifications, and device or stream switches to ensure they do not break prior guarantees.
- **Delayed or repeated execution**. On each launch, recheck only the conditions that may still change and affect correctness. Clearly define which values allow in-place updates and which changes require parameter updates, re-binding, or rejection before launch. Retaining tensor references or comparing version numbers is insufficient to prove storage validity. Even if addresses are the same, ensure that the valid access span does not exceed the current storage capacity and that alignment and aliasing constraints still hold.

The current alignment cannot be guaranteed by shape and contiguous layout. Determine based on actual view offset, effective access span, and declared requirements. Allow valid in-place operations and zero-copy. When necessary, select compatible variants according to entry conventions, fix, and recheck, or reject before launch. Do not silently replace the write target specified by the caller.

## 4. Devices, contexts and streams

Actual devices are admitted based on project standards. When looking up functions, configuring properties, and launching, the module, function, context, and used stream must be compatible. Verify the accessibility of the actual pointer on the execution device, and explicitly handle remote mapping according to the communication contract. Prohibit inferring the environment of subsequent calls solely based on the current device at construction time.

Follow the current stream's entry using the target device's current stream during execution. Entries with fixed streams or explicit stream passing adhere to their declaration and re-validate on stream switch. Allow reusing, entering, and resuming the target device scope via device binding, or reject early if incompatible. Do not force synchronization for device checks.

## 5. Concurrency and reentrancy

When sharing a Launcher, no other call may overwrite the pointer slot, scalar, by-value descriptor address, stream, or mutable launch configuration until the driver completes argument fetching. Modules and read-only templates may be reused. Call isolation, exclusive borrowing, or serial guarantees provided by existing callers are allowed. Thread-local storage must also handle reentrancy within the same thread. Do not rely by default on the Python interpreter lock or use global serialization to mask resource conflicts.

## 6. Caches, workspaces and graph capture

- Fixed conditions are overridden by cache keys, instance scope, or hit guards. When addresses, weight versions, streams, or communication groups change, only resources dependent on the condition are invalidated. For example, functions can continue to be reused, but TMA descriptors with old base addresses must be updated or rebound.
- Check workspace capacity, alignment, offset, read/write overlap, and concurrency usage. Communication addresses and counts must use valid integers as per the interface requirements. Range calculations cannot replace allocation length, peer mapping, and ownership proof.
- After parameter fetching is complete, host parameter slots can be reused. Buffers and mappings still accessed by the device must be retained until the last access completes. Across streams, execution order and storage lifetime are separately guaranteed. Prioritize existing stream dependencies, events, and allocator mechanisms.
- For paths supporting CUDA Graphs, resources that cannot be created during capture must be prepared before capture. Cold mismatches during capture must exit according to the agreement before side effects. Replay may bypass Python guards, so ensure addresses and resources are valid during replay. Update, re-capture, or reject reuse as supported when changes occur.

## 7. Fallback and error propagation

Specify the pre-check endpoint and first side effect. Report unsupported cases by agreement before launch. Execute the original path at most once. Collective communications ensure participants select compatible branches according to protocol. Prohibit full retry after writing visible state, advancing counters, or initiating communication. Check launch return values, propagate execution errors, and retain existing asynchronous error reporting mechanisms. Prohibit treating driver errors as candidate mismatches.

## 8. Hardware optimizations and validation

Preserve applicable PDL, Cluster Launch, Persistent Kernel, dedicated precision paths, descriptor reuse, Graph Replay, and compute communication overlap. Allow dedicated Launchers, pre-bound arguments, and pre-allocated workspaces. If shared interfaces introduce additional launches, synchronization, serial waits, conversions, copies, allocations, or global intermediate buffers, justify the necessity and compare critical paths against [Runtime Special Validation](rules.md#runtime-validation). Reduce the scope of sharing or adjust the implementation when degeneracy can be repeated. Correctness fixes must not revert known erroneous behavior due to performance degradation.
