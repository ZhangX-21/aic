# Operator validation and delivery

Prepare AIC, PyTorch, MLIR Python bindings and persistent output directories according to [project environment and test record specification](../../aic-compiler-design/references/rules.md). Check workspace and actually imported packages first. Switches read during import require a new process. Record results in the validation report including failures, skips, timeouts, and unverified items.

## 1. Verify import and dispatch using RMSNorm, Softmax and Matmul

Run [operator_cases.py](../scripts/operator_cases.py) from the repository root. First configure the project Python and MLIR bindings. Use a clean process to clear previous scheduling, forced fallback, injection, and precision switches. The script's CUDA mode defaults to Poly and default tiling. The default mode for regular CUDA compilation is auto.

```bash
source scripts/env.sh
case_py=.comate/skills/aic-operator/scripts/operator_cases.py
python "$case_py" rmsnorm --show-ir
python "$case_py" softmax --show-ir
python "$case_py" matmul --show-ir
```

Validate optional [compute Regions](../../aic-compiler-design/references/contracts.md#passing-compute-regions-between-stages) using the existing shared MLIR build that can run `bash scripts/build_mlir.sh --compute-only`. Set `AIC_COMPUTE_REGIONS=1` separately for the above command or the following CUDA command. The script checks the group count and categories. Compare the extracted results, actual launches, GPU MLIR, and PTX on both sides of the switch. Allow the input MLIR to include additional compute containers.

If the target contains multiple independent nodes, refer to [fusion validation](../../aic-fusion/references/validation.md).

Offline mode retains `torch.ops.aten._fused_rms_norm.default` via `symbolic_trace` to avoid premature expansion on CPU. Matrix multiplication traces `torch.mm` with `make_fx`. Check real Linalg, MLIR verifier, root operations, and read/write mappings. This path bypasses CUDA AOT decomposition and launch. Use an allocated idle CUDA device and a writable output directory during validation.

```bash
mkdir -p .cache
out=$(mktemp -d .cache/aic-op.XXXXXX)
python "$case_py" rmsnorm --cuda --dump "$out/rms" --bench 3
python "$case_py" softmax --cuda --dump "$out/soft" --bench 3
AIC_SOFTMAX=0 python "$case_py" softmax --cuda --dump "$out/soft-unfused" --shape 7 127
python "$case_py" matmul --cuda --dump "$out/mm" --bench 3
```

| What to look at | [RMSNorm](examples/rmsnorm.md) | [Matmul](examples/matmul/example.md) |
|---|---|---|
| `fx/*_full.txt` | `F.rms_norm` after AOT retains `_fused_rms_norm` and output index | two inputs and single output of `torch.ops.aten.mm.default` |
| `0_input.mlir` | SUM reads `(m,h)` and writes `(m,0)`, outputting rounded tail | Zero initial value, `linalg.matmul`, generalized A, B, C projections |
| `gpu_kernels.mlir`, `kernels.ptx`, profiler | planned vector width, threads, and unrolling, actual launch counts before and after fusion | `mma.sync` or `tcgen05.mma`, matching the expected plan and launch name |
| Check and Timing | Default `[1024,4096]`, up to 1 BF16 ULP for torch, with higher precision reference | Default `M=N=K=1024`, allow TF32, relative L2 less than `1e-3` compared to double reference |

- `--cuda` calls `torch.compile`. The script records the actual emitted Poly kernels during the first compilation. After running, it compares the full GPU event name sequence from the profiler. It then validates the imported IR, output shapes, strides, device, type, and numerical values. If profiler permissions are unavailable, it cannot claim to have validated the device path.
- Each command uses a non-existent `--dump` subdirectory. Without `--bench`, only functional validation is performed. With `--bench 3`, validation occurs before timing. The script alternately tests torch and the current configuration, outputting warm and cold reads per round. Different candidates use new processes. Corresponding torch baselines must be retained separately.
- RMSNorm and Softmax use `--shape M H`. Matmul uses `--shape M N K`, and the script explicitly enables TF32 for this case. `--mode direct` only verifies the existing single-kernel Matmul path, requiring an actual launch of `aic_mm`. In-graph programs, shard reductions, padding, and explicit library calls each have their own launch contracts.
- [Softmax reuse check](implementation.md#combine-elementwise-operations-and-reductions) defaults to a contiguous FP32 input `[1024,1024]` on the last axis with random seed 13. After import, check the reduction axes, kept dimensions, and `math.exp2` for MAX and SUM. For torch, use `rtol=1e-4, atol=3e-5` and report the maximum absolute error. When fusion is supported, require one SOFTMAX plan and one launch. When fusion is disabled, require two reduction plans for MAXIMUM and SUM, and check all auxiliary kernels. The row length boundary comes from [softmax_fits](../../../../aic/sched/nvgpu/common/reduction.py), and retesting is synchronized when the threshold changes.
- If you only need to practice `@lower` and type rejection, use `python .comate/skills/aic-operator/scripts/square_example.py --show-ir`. Register FP32 square locally, validate FP16 rejection, and append `--cuda` to check contiguous and transposed inputs.

**Check row length boundaries.** Use the following commands to check SM100 defaults. The 32768-column case uses one kernel and the 32769-column case uses three. Compare both against the reference. Keep a separate output directory for `AIC_SOFTMAX=0`. These cases test dispatch boundaries. Measure performance on actual workload shapes separately.

```bash
python "$case_py" softmax --cuda --shape 7 32768 --dump "$out/soft-limit"
python "$case_py" softmax --cuda --shape 7 32769 --dump "$out/soft-over"
```

## 2. Checks for a new operator

| Validation level | At least prove what | Check first when failed |
|---|---|---|
| Schema and FX | Eager execution, the fake implementation and actual FX agree on arguments, result count, shapes, types and aliasing | Upstream decomposition, functionalization, passes, policy and registration order |
| Linalg | Each output contains real computation, IR is parseable and verifiable, mapping, reduction axes, initial values, rounding match the reference | `import_fx`, output stride, tag whether hides empty computation, whether premature generalization |
| Dispatch | Represents input matching to candidate, out-of-bound inputs are rejected or fallback to expected path | `backend._compile`, partition graph, template priority, and real kernel |
| Physical plan | Grid covers input, vector accesses are in-bound, tiling is complete and no duplicate writes, resource checks are effective | Boundary testing of scheduling and lowering, IR generation and launch argument validation |
| Execution results | Compare each output against the reference and verify that cache and state updates occur exactly once. | Input addresses, precision, ordering dependencies, auxiliary kernels and writeback |
| Performance and Regression | Compare the original implementation and candidate under the same conditions, checking adjacent shapes and shared callers | Cache cold/warm, selection threshold, fusion range, extra copies and synchronization |

- Select shapes that include actual high-frequency inputs, minimum values, vector widths, and boundaries around tiling. When applicable, cover empty inputs, odd tails, non-contiguous views, non-zero offsets, different pointers, repeated calls, and extra consumers. For multiple outputs, check all returns, take only one, reorder returns, and handle extra consumers. For communication and capture, append multiple ranks, change streams, warm up, and replay based on scenarios.
- Compare encoded bytes and the number of differences bit by bit. When allowing errors, pre-agree on ULP or absolute and relative error, covering zero values, cancellation, extremes, NaN, Inf, and overflow. During quantization, check codebook, scale effective bits, layout, and padding contracts.
- Use `AIC_DUMP_FX` and `AIC_DUMP_DIR` to save the actual graph, `0_input.mlir`, `1_fused.mlir` after successful grouping, and GPU IR and PTX where applicable. Compare the object returned by compilation with the kernel names, counts and order in the profiler. Even with `fullgraph=True` the backend can return eager execution. A miss under `AIC_COMPILE_MODE=direct` can proceed to Poly, and `poly` can still select a specialized template. Verify the generated code and runtime evidence directly.
- Distinguish clearly between unmatched, invalid candidates, explicit configuration errors, and runtime failures. Validate that the original library or graph is executed exactly once during fallback. Do not recover via full replay after state writes or communication launches.

## 3. Choose regression tests by change scope

This use case verifies the existing path. New operators must add their own positive and negative examples, benchmarks, and real call tests. When devices and external libraries are not available, list the reasons for skipping.

```bash
python -m pytest -q -rs tests/codegen/test_linalg_entry.py tests/codegen/test_importer_registry.py tests/codegen/test_importer_types.py tests/codegen/test_importer_precision.py
python -m pytest -q -rs tests/codegen/test_importer_compute.py
python -m pytest -q -rs tests/codegen/test_elementwise_plan.py tests/codegen/test_elementwise_broadcast.py tests/codegen/test_elementwise_views.py
python -m pytest -q -rs tests/codegen/test_reduction_plan.py tests/codegen/test_group_quant.py
```

- When mechanically modifying the Importer, switch `strided` and `fast_math` for unaffected FP32, BF16, FP16, and non-contiguous graphs. Compare the resulting MLIR before and after. Explain expected semantic differences and perform a check against the reference. Regress shared import paths in `tests/codegen/test_attention_plan.py`, `tests/codegen/test_fp8_import.py`, and `tests/codegen/test_importer_precision.py`. Verify device and dependencies first.
- Modify [compute.py](../../../../aic/importer/compute.py) by checking the kernel summary, launch, and error in `tests/codegen/reduction_snapshot.py`. Compare each item between `0_input.mlir`, `gpu_kernels.mlir`, and `kernels.ptx` for the same configuration. After reading MLIR, constants may be lifted, so check the original constant values, computation order, and final rounding separately. If there is a latency discrepancy between two processes, alternate replay using the same process to confirm.
- When modifying scheduling, shared codegen, or dialect, add fixed plan, invalid coverage, shared operator, and target device test cases according to the [project validation specification](../../aic-compiler-design/references/rules.md). Update the [file index](../../aic-compiler-design/references/files.md) when changing source code directories or entry points, and run `python .comate/skills/aic-compiler-design/scripts/check_map.py --smoke`.

## 4. Performance measurement protocol

Follow the [shared performance comparison](../../aic-compiler-design/references/validation.md#performance-comparisons). Operator comparison retains the original implementation, Poly, and actual available specialized candidates.

[graph_time in operator_cases.py](../scripts/operator_cases.py) uses CUDA Graph and events. Warm up with 20 replays. For warm L2, the default is the mean of 200 consecutive replays. For cold L2, each run first writes a 256 MiB buffer. Report the median of 51 samples in µs. To retain raw samples, use a benchmark that records individual runs. Flushing can add writeback costs.

## 5. Report for users

Choose the tables that apply to the change and summarize the results in the change description. Reuse a case ID only for the same device, shape, layout, precision, visible outputs and timing scope. See [arithmetic intensity and roofline](../../aic-kernel-optimize/references/performance-model.md) for formulas and references. Mark missing data as “unmeasured” with a reason, use N/A for inapplicable fields and list failures separately.

### Table 1. Theoretical performance

Before implementation, fill in the workload shape. Note the counting convention for F, the read/write details for Q_min, the source of reference values and working frequency, and the model goals. Estimate line by line for different instruction paths or memory hierarchies.

| Use case, shape, and layout | Input / Accumulation type | F (FLOP) | Q_min read + write (B) | Intensity (FLOP/B) | P_ref (TFLOP/s) | B_ref (TB/s) | Break-even (FLOP/B) | Computation / Memory / Ideal time (µs) | Expected bottleneck |
|---|---|---|---|---|---|---|---|---|---|
| Device and representative shape | With precision allowance | Effective workload | With weights etc | F / Q_min | Note instructions | Note level | P_ref / B_ref | Both and larger value | Write validation method |

### Table 2. Measured throughput, bandwidth and efficiency

Record tested paths separately for actual baseline, Poly, Direct, or library candidate. Split into cold and hot paths. For compute-bound cases, focus on throughput and compute utilization. For memory-bound cases, emphasize effective bandwidth. Report per-layer bandwidth and utilization when counters are available. When latency is the limiting factor, include launch count, parallelism, and tail wave evidence.

| Use case, implementation, and cold/hot | Actual Kernel | Time (µs) | Effective Throughput (TFLOP/s) | Effective Bandwidth (TB/s) | Compute Reference Utilization | Measured Bandwidth (TB/s) and Utilization | Roofline Efficiency | Actual Bottleneck and Evidence |
|---|---|---|---|---|---|---|---|---|
| Association Table One | With Auxiliary Kernel | Same Scope Statistics | By F | By Q_min | P / P_ref | Specify Level, Counter, and Reference Value | T_ideal / T | Measured or To Be Verified |

In the table, list the logical read and write volumes and their changes. If profiler data is available, supplement with the read and write bytes for DRAM, L2, and shared memory separately. When only effective bandwidth is present, report the ratio relative to a comparable copy or read/write baseline. Do not use this to report hardware bandwidth utilization.

### Table 3. Final validation results

For each case, compare expectations in Table 1 against the evidence in Table 2. State whether the workload met its goal. Report correctness, actual integration and performance separately.

| Device and Shape, Layout | Actual Path and Kernel | Numerical Difference / Total | Baseline µs | Candidate µs | Speedup and Variation | Bottleneck and Evidence | Default Enable Scope |
|---|---|---|---|---|---|---|---|
| Use Case ID and Configuration | Include Auxiliary Kernel | Note Criteria | Note Cold/Hot | Same Scope | Round, Median, and Range | Reference Table Two, Explanation and Deviation from Expected | Support and Reject Conditions |

- Attach the modified files, reproducible commands, environment, original outputs, rationale for default choices, method to disable, and remaining gaps. Explain whether the functionality is correct, whether the compilation matches, and whether the performance meets the targets.
- Update the relevant section of [Architecture Guide](../../../../docs/architecture.md) when sharing rules change. Reusable troubleshooting steps are available in [Operator Experience](findings.md).
- Use the repository's submission and review process. Submit, push, and open PRs according to user authorization scope. Verify the change scope before delivery. Avoid mixing changes from other workspaces.

[Support level](../../aic-compiler-design/references/validation.md#levels-of-compiler-support) and [generation path and shared regression](../../aic-compiler-design/references/validation.md#code-generation-and-shared-regression-tests) are associated with the same test case number.
