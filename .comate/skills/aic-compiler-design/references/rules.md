# Engineering checks and validation

From the repository root, prepare the environment following the [build guide](../../../../README.md#build-from-source), and adhere to the [contribution guide](../../../../CONTRIBUTING.md). Use synthetic inputs. Clear machine paths, private data, and weights before sharing logs and IR. Record the run command, devices, software versions, switches, input features, results, and reasons for skipping. Use a new directory for each dump to avoid misreading old artifacts.

## Environment and source index

```bash
python .comate/skills/aic-compiler-design/scripts/check_map.py
source scripts/env.sh
python .comate/skills/aic-compiler-design/scripts/check_map.py --smoke
python scripts/audit_compiler_paths.py --check
python examples/quickstart.py
AIC_SCHEDULE=poly python examples/matmul.py --dump-dir .cache/poly
AIC_TARGET=cpu AIC_TEST_DEVICE=cpu AIC_SCHEDULE=poly python tests/test_m0.py
```

[check_map.py](../scripts/check_map.py) uses only the standard library by default. Pass `--root` to specify the repository. It checks the [Python source index](files.md) for directories, responsibility and ownership fields, files and top-level definitions. Add each new file to its directory table. List only classes and functions defined there in the third column, or “—” if none. Verify responsibilities and dynamic call relationships separately against source.

`--smoke` also checks the actual imported repository, ATen registration, external GroupQuant test registration, and the mapping of four matrix multiply schedules to three backends along with K dimensions. It does not launch GPU kernels. CPU numerical results still require validation against `0_input.mlir` and `1_llvm.mlir`, identifying Poly, base, and original graph fallbacks.

## Choose tests by change scope

Add match and decline test cases for the changes in `tests/codegen/` or `tests/dialects/`. The table below lists the starting points in `tests/codegen/`. Run with `python -m pytest -q -rs` and file path. Check the skip reasons and mark device, framework, or multi-GPU conditions.

| Scope | Test file |
|---|---|
| FX, Partitioning, and Module | `test_fx_fallback.py`, `test_module_registration.py`, `test_cpu_poly.py` |
| Registration and Semantics | `test_importer_registry.py`, `test_importer_contracts.py`, `test_importer_composition.py`, `test_semantic_contracts.py` |
| Region and Fusion | `test_compute_regions.py`, `test_operator_regions.py`, `test_fusion_candidates.py`, `test_fusion_registry.py` |
| Layout, Reduction, and Quantization | `test_elementwise_views.py`, `test_reduction_plan.py`, `test_group_quant.py`, `test_fp8_import.py` |
| Physical plan and target | `test_lowering_contracts.py`, `test_schedule_contracts.py`, `test_nvgpu_target.py`, `test_nvgpu_ptx.py` |
| Binding and Execution | `test_runtime_contracts.py`, `test_collective_contract.py`, `test_linalg_entry.py` |

When using shared code generators, run `python -m pytest -q -rs tests/codegen tests/dialects`. Use `python scripts/check_codegen.py --staged` to check the staging area before submission. Specify unstaged emitters and reused generators with `--files`. Full dialect checks depend on a complete LLVM build of this repository.

### Problem validation

Use `tests/codegen/test_problem_contracts.py` to verify import dependencies, component isolation, nested immutability, instance hashing, and field origins. Test shape-preserving different roles, quantization rounding, external strides, input-output order, and invalid inputs according to [field boundaries](contracts.md#logical-contracts-and-implementation-boundaries). Confirm that logically valid but hardware unsupported cases are rejected by the implementation layer.

### Lowering validation

- Check against the [Lowering contract](lowering.md). Record entry points, callers, field sources, shared scope, and rejection locations item by item. Inspect absolute imports, relative imports, dynamic registration, scripts, and indices. Validate there are no reverse dependencies, cycles, or legacy forwards.
- Use equivalent inputs to test selection and direct binding for success and rejection. Cover explicit configuration, type errors, resource boundaries and incompatible targets. For multi-kernel programs, include a case where the main kernel is valid but a later stage is unsupported. Verify rejection before emission.
- Check against the next section for validation of the valid plan, generated results, execution accuracy, and fallback. Distinguish offline proof from target hardware verification and record uncovered conditions.

### BackendPlan validation

- Check field mapping from Schedule to physical plan against [physical plan](backend-plan.md). Cover unknown keys, illegal enums, conflicting combinations, forced values, and downgradable hints. Validate equivalence between auto and direct binding.
- Attempt to modify external inputs during nested layout and construction to ensure the delivered plan remains stable. Verify that emission, launch, and allocation use the same variant and capacity.
- Compare the IR, launch information, and device results generated from a valid plan. Construct examples with invalid IR for subsequent kernels, asserting that the first kernel constructor was not executed. Dynamically check the condition for binding rejection.

### Dialect validation

Use the built MLIR environment in the repository root. Run dialect tests for daily modifications. For cross-dialect or shared Builder changes, run the following checks.

```bash
python -m pytest -q tests/dialects
python scripts/audit_dialects.py --check
```

`--check` runs structural checks and full interface probes in the current working tree. Each new shared build entry point must have a verifiable example. Run `--structure` or `--check-probes` for targeted diagnostics. Verify the following based on the scope of changes.

| Coverage level | Validation evidence |
|---|---|
| Entry | Build, parse, and validate within a legal parent region and symbol context. Each entry has a single valid example to prove the path is available. |
| Parameter | Keep the instruction declaration unchanged, replacing SSA and actual parameter types positionally. Fixed signatures allow MLIR to reject after IR generation. Inputs with different metadata should validate that the declaration, parameters, order, and results are preserved. Optional parameters respectively cover omission, valid input, and invalid input. |
| Combination | Ensure each actual argument remains consistent with its declaration, breaking only one association at a time. Cover scalar-vector mix, mismatched vector lengths, missing or extra dynamic dimensions, layout symbol mismatches, and same quantity but different types in branches or nested results. Preserve valid counterparts for each item by checking with different homogeneous values in sequence. Record negative cases by responsibility phase. For rejections during commitment construction phase, assert rejection and ensure no failed operations in outer fragments. |
| Native validation | For affected LLVM overloads, valid examples are translated using the repository-built `build/bin/mlir-translate --mlir-to-llvmir`, then verified with `build/bin/opt -passes=verify -disable-output`. Record results from each stage of MLIR, translation, and LLVM verification. Retain signatures that passed MLIR but failed at the native stage as regression examples. |

When modifying names or region management, construct interleaved emissions on the same Builder according to [Naming and Region Lifecycle](dialect.md#naming-and-region-lifetimes). Sub-regions are reserved first, parent regions allocated later, sibling branches reused, and the constant pool is initially allocated with a callback error on re-creation, followed by re-build. Parse and validate the complete IR after retrying, checking outer submitted definitions, insertion positions, and result references. Allow number holes and prohibit reusing already allocated auto-numbered identifiers.

Include confirmed negative cases and valid counterparts in `tests/dialects/` or corresponding probes. Save modified interfaces and probe results before compatibility refactoring in a temporary directory, checking changes in IR, parameter order, return types, and diagnostic phases. Generate manifests and call reports as described in [Usage Guide](../../../../scripts/audit_dialects.py). When involving GPU emission, compare original and normalized MLIR, PTX, launch ABI, and runtime correctness. Continue Codegen-specific validation if execution paths are affected.

### Codegen validation

Follow the [emission and product constraints](codegen.md#emission-and-artifact-requirements) to check affected paths. During file-by-file review, record entry points, callers, field sources, final read points, rejection locations, evidence, and uncovered conditions. Separate already reproduced violations, static risks, and missing evidence, and mark the responsible stage. No code modifications are required during review.

| Check item | Pass condition |
|---|---|
| Fixed Plan Re-Emission | Reuse the same plan and binding, change relevant planning switches such as AIC_VEC or AIC_FAST_MATH. Compare normalized IR, numerical properties, vector memory accesses, and launch information. Ignore semantically irrelevant SSA renamings. Also test re-planning that can respond to options as specified. |
| Static rejection | Construct valid and invalid pairing test cases for actual supported entry points. Cover conflicting arguments, insufficient capacity, and invalid subsequent stages. Assert failures do not execute the first Builder, while valid stride views still pass. |
| Modular reuse | Validate correctness, rejection paths, and performance for each affected real caller individually, covering applicable precision, layout, boundary, and fusion variants. Compare target instructions, registers, spills, shared memory, synchronization, launch counts, and additional reads/writes before and after reuse. Conduct empirical testing per caller according to [performance comparison](validation.md#performance-comparisons), prohibiting the use of overall averages to mask local degradation. Offline compilation cannot guarantee no performance regression. |
| Artifact handoff | Check default and custom names, argument positions, workspaces, launch order and final target code for applicable variants. When using cluster or register limits, test the combination and interactions with existing attributes. Explicitly reject conflicts. |
| Dynamic rejection | Reuse the compiled output with incorrect arguments. At a protected public boundary, verify that the launch count is zero, no state has been written, and communication counters have not advanced. Use simulation or interception to prevent execution of known unsafe kernels. |
| Instruction and Synchronization | Record inline instructions, call sites, dialect capability gaps, and test cases item by item according to [mandatory checks](codegen.md#inspect-the-generation-path). If the reason is compiler changing instructions, retain the target code comparison under the same conditions. Passing the check script or test coverage alone is insufficient for validation. |

Perform checks only on the relevant mechanisms. Before and after reuse, fix the same schedule and inputs, isolate the impact of the component, and validate the full call according to the actual dispatch. For differing callers, associate specific test cases, generated results, and measured data in [Generation Path and Shared Regression](validation.md#code-generation-and-shared-regression-tests). If performance changes cannot be distinguished from measurement fluctuations, retest. If essential evidence is still lacking, mark as unvalidated and retain the original preferred path.

### Runtime validation

Follow the [runtime contract](runtime.md) to select the paths affected by the change. Distinguish normal public calls from probes that violate call preconditions and simulation-driven evidence. Record actual guard sources for internal entry points. List unverified real-world behavior separately.

| Scope of Change | Validation Method |
|---|---|
| Artifacts and arguments | Cover first binding and cache hits. Test same-shape inputs at different addresses, misaligned slices, overlapping external outputs and workspace capacity boundaries. Reject invalid arguments before the affected kernel launches. Where layout conversion is allowed, verify actual addresses, outputs and additional copies. |
| Device and Concurrency | Switch devices and streams during construction and execution. Interleave parameter fetching for shared instances. At the driver entry, verify each received set of parameters, descriptors, and streams. If exclusive usage is required, validate that it is guaranteed not to be bypassed. |
| Resource and Graph | Validate cross-stream waiting, buffer reuse before the last read, capture cold mismatches, replay after warmup, and handle address changes. Compare branch and communication counts across ranks when communication is involved. |
| Side Effects | Inject failures after pre-check rejection and first write or communication, checking original call counts and state changes. Post-write errors must propagate and not be replayed. |
| Performance | Follow [performance comparisons](validation.md#performance-comparisons) to measure steady-state host submission, GPU execution, graph replay where applicable and end-to-end module latency separately. Avoid per-call device synchronization when timing host submission. Compare launch counts, copies, peak device memory, concurrent streams and compute/communication overlap to locate repeatable regressions. |

#### Guard and interface review

- From the perspective of the actual caller, explain the need addressed by each separated interface. After checking the public contract and compatibility, merge entries added only for hypothetical scenarios. Separate microbenchmarks are insufficient to prove production needs.
- When adding hot path checks, identify conditions that may cause failure, reasons upper layers cannot cover, and measured overhead. For existing guaranteed coverage internal misuses, prioritize constraining generation logic and test on real entry points to avoid repeated defenses.
- Remove checks by listing all reaching paths and alternative guarantees. Test first call, cache hit, valid data update, and potential future invalidation. If the exception can be externally triggered or resource validity cannot be proven, retain validation or reject before side effects.

#### Timing individual runtime stages

Select affected projects based on the actual interface. When there is no independent binding interface, record the first and stable calls of the real entry point. Note which path the production caller takes and report the results of that path separately.

| Metric | Timing Boundary |
|---|---|
| Cold Bind | First binding to launchable, noting compilation, module loading, resource allocation, and initial states of all levels of cache |
| Warm Bind | Warm up and rebind with the same configuration, including argument checking, cache lookup, and necessary parameter updates |
| Prebound Run | Completes binding outside the timing interval, repeatedly executes the same binding, includes dynamic guards and launch submission |
| Bind + Run | Bind and execute consecutively within the same timing interval each round, directly measuring the combined overhead |
| Direct Call | Called through a standard public entry point, retaining actual dispatch and argument preparation |
| Graph Replay | Perform warmup, capturing, and instantiation outside the timing interval. Note the workload per graph. Distinguish replay submission from device time. |
| GPU Kernel | Measure kernel execution with device events or analyzer, note kernel count, dependencies, stream, and timing range |

The host timing stops when the batch call returns, with the group end synchronization placed outside the timing interval. If the group end synchronization is included, it should be noted as the single-time cost derived from the total batch completion time. Measure each phase separately to avoid inferring binding cost by subtracting two medians. Compare the absolute and relative changes before and after. If performance regression is reproducible, identify the specific phase and verify the overhead of repeated metadata reads, object construction, table lookups, and synchronization. Explain the conditions guaranteed by retaining the overhead and its impact on real callers. Retest performance after optimization with the rejection path of failed binding.

## Comparisons with fixed artifacts

Correctness, measurement scope, support level, and shared regression are in [Shared validation](validation.md). Compare generated artifacts by associating MLIR, PTX, and launch parameters with the actual execution path item by item.

Save the MLIR with fixed scheduling, launch parameters, and PTX for matrix multiplication using the following command. Use `--mlir-only` to skip PTX compilation. Each version must be in a separate directory. Compare files one by one. Offline snapshots do not guarantee target hardware performance.

```bash
mkdir -p .cache
out=$(mktemp -d .cache/gemm.XXXXXX)
python .comate/skills/aic-operator/scripts/gemm_snapshot.py "$out/cases"
```
