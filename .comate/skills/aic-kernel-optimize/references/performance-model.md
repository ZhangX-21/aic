# Arithmetic intensity and the roofline model

## 1. Count operations and bytes

For each representative shape, fixed device, layout, input, and accumulation precision, visible output, fusion boundary, and timing range. Compare against the [shared validation](../../aic-compiler-design/references/validation.md) record to capture the full call range. When comparing as a whole segment, include auxiliary kernels and necessary transformations. Kernels that overlap in execution are counted based on their actual elapsed time.

| Quantity | Statistics Method | Purpose |
|---|---|---|
| Effective Compute `F` (FLOP) | Counted by mathematical semantics, with multiply-add counted as 2, real GEMM approximately `2MNK`. Specify the counting method for divisions, special functions, integer or quantized operations | Same numerator for candidate problems. Additional recomputation and padding are listed separately |
| Minimum memory access count `Q_min` (B) | Mandatory input and output for each partition, each data is counted once, including weights, indices, scale and visible intermediate results | Describe the data requirements of the algorithm, used for comparing effective bandwidth |
| Logical traffic of the implementation `Q_impl` (B) | Estimate each kernel's requested reads and writes from the plan or code. Include repeated loads across blocks, temporaries, packing and partial reductions. | Explain how fusion, layout and tiling change traffic. |
| Layered Measured Traffic `Q_L` (B) | Use profiler to collect read and write counts for each layer such as DRAM, L2, shared memory, list counters and conversion methods | Evaluate data reuse and bandwidth for each layer. Byte counts for different layers should be used separately and not summed |

The computational intensity for the same problem is `I = F / Q_min` (FLOP/B). For example, fusing eliminates an intermediate result of size S bytes, reducing logical traffic by `2S` while keeping algorithmic intensity unchanged. The reduction in DRAM traffic depends on the cache. If the output contract changes, re-derive F and Q_min.

## 2. Estimate compute and memory time

Choose reference throughput `P_ref` (TFLOP/s) for the device, clock, precision and instruction. Choose reference bandwidth `B_ref` (TB/s) for the memory level, working set, cache state and read/write mix. State sources and conditions. Distinguish specified peaks, measured sustained ceilings and comparable library baselines. The formulas below use decimal throughput units, FLOPs and bytes as inputs and µs for time.

| Metric | Formula | How to Determine |
|---|---|---|
| Break-even point (FLOP/B) | `I_ridge = P_ref / B_ref` | Investigate memory access if below the break-even point, compute if above, and both if close |
| Compute time | `T_compute = F / (P_ref × 10⁶)` | Estimate based on the selected compute path |
| Memory access time | `T_memory = Q_min / (B_ref × 10⁶)` | Assume this layer needs to transfer these bytes. Estimate the traffic for this layer separately when warm cache reuse is applicable |
| Ideal time | `T_ideal = max(T_compute, T_memory)` | Assuming compute and memory access are fully overlapped, ignoring launch, synchronization, dependencies, and tail blocks |
| Throughput ceiling (TFLOP/s) | `P_roof = min(P_ref, I × B_ref)` | As the optimization target under the same metric |

Use peak values to derive the model's lower bound. Use library or sustained measurement values to derive reference timing, allowing candidates to exceed the reference. Pure data movement only estimates memory access terms. Mixed instructions are split by the main workload, avoiding the use of Tensor Core peak values to evaluate scalar reductions or special functions.

## 3. Derive efficiency from measured time

Convert the measured time `T` (µs) of the same use case to cold and hot results. Report utilization and efficiency as percentages.

- **Compute throughput** `P = F / (T × 10⁶)` TFLOP/s, and reference utilization as `P / P_ref`. For compute-intensive workloads, also report compute intensity, effective bandwidth, and instruction path, checking pipeline gaps and workload distribution.
- **Effective bandwidth** `B_eff = Q_min / (T × 10⁶)` TB/s, compared against a baseline measured in the same effective bytes. Memory-intensive operations list read and write bytes, repeated reads, and temporary writes back. Measured layer bandwidth is `B_L = Q_L / (T × 10⁶)`, with layer bandwidth utilization `B_L / B_ref_L`, requiring reference values from the same layer.
- **Roofline Efficiency** `T_ideal / T`. For the same workload and throughput metric, use `P / P_roof` to verify. When drawing layered Roofline, replace `Q_min` in strength and memory access items with `Q_L` and use the bandwidth of this layer. If using instruction count statistics for FLOP, indicate the execution volume and adjust the throughput numerator accordingly.

When efficiency exceeds 100%, first check counters, units, cache hierarchy, instruction path, and reference values. Retain measurable metrics and note untested items if there is no matching reference or counter. Roofline provides the priority direction for investigation, but actual bottlenecks require counter or control variable experiments to confirm.

## 4. Multiple stages and parallelism

- Report `F, Q_min, Q_impl, Q_L` for each stage. Recompute `Q_min` for the entire chain from the external contract. Include intermediate tensors in `Q_impl` according to actual reads and writes. Timings must include partial-result reductions, auxiliary kernels and required conversions.
- Serial stages can accumulate time estimates. When overlapping is possible, estimate the critical path based on dependencies. Finally, verify against the timeline. For small shapes, consider launch, synchronization, and [tail wave](execution.md) separately.
- For complex instruction mixes, [estimate cycles](../../ptx-instruction-costs/references/cost-model.md) separately for independent pipelines and critical dependencies. State the uncertainty if only PTX is available. See the [historical baselines](architectures/sm100/baselines.md) for reference values and [row reductions](examples/rmsnorm.md) and [fused writeback](examples/matmul-epilogue.md) for examples.
