# Locate hotspots from measurements

## Choose a method for the available data

- Use runtime logs and end-to-end benchmarks to locate slow workloads. If new stage timings are needed, collect them through the user-specified entry point. Separate queueing, data loading, transfers, model execution and postprocessing. Overlapping stages need not sum to total elapsed time.
- Profiler, manual instrumentation, and operator tables explain call frequency and input distribution. Associate code with actual call stacks, layer numbers, and shapes. Asynchronous device timing reads after full dependency completion, avoiding per-operator synchronization and changes to parallelism.
- The timeline is suitable for identifying synchronization waits, resource contention, and multi-stream overlap. If there are no reliable phase tags, resample using the original program's scope markers or iteration boundaries. Collect performance baselines without a profiler and short-time attribution samples separately.
- When analyzing memory targets for peak, identify which allocations are concurrently live. Distinguish active, reserved, fragmented, and cross-iteration growth. Accumulated allocated bytes do not represent the peak.
- When estimating latency gains across workloads, multiply the time saved per occurrence by the actual number of occurrences, then divide by the total number of requests or iterations. Do not re-weight when the total amount is already known. Throughput is calculated as the equivalent amount of effective work divided by the total wall-clock time. Quantiles are computed from the original samples.

Take an offline visual inference example. Assume that out of every 100 batches, 80 are small images and 20 are large images. The small image path saves 0.4 ms per batch, and the large image path saves 1 ms per batch. If the savings occur on the serial path, the average per-batch gains are 0.32 ms and 0.20 ms respectively. Optimizing for average latency prioritizes small images. If the goal is P99, first validate the distribution of slow batches. These numbers are for illustrative purposes only.

## Profiler tables

Verify header and metrics definition. If the user provides aggregation logic, further verify. Exclusive time and node time with sub-calls are separated and aggregated at the same level. Do not multiply by call count if total time is already provided. If only mean and count are present, sum mean multiplied by count, then divide by the total of the same window, phase, and rank. If denominator is missing, only provide percentage within the listed items. CPU emission duration and asynchronous GPU workload are separated. If only Top-N or aggregated table is provided, do not infer parallel overlap and long tail.

## Timelines

Use stage boundaries, clock units, process, and device identifiers from user data. Aggregate only the actual overlapping event durations within the window. Combine range markers, emission associated ID, execution graph nodes, or call stack to validate ownership. CPU ranges cannot directly prune asynchronous GPU work. Retain unowned items when same-named events cannot be distinguished.

- The workload ratio is the sum of the durations of events in the group divided by the sum of the durations of all events of the same type in the same window. The number of events does not represent the number of module calls.
- Active time is the union of time intervals within each group. When multiple groups run in parallel, the sum of their window percentages can exceed 100%. Exclusive intervals are not the same as eliminable latency.
- When full stage boundaries are missing, the span between the first and last device events omits idle times at both ends. Analyze queuing and synchronization in combination with the host timeline.
- Synchronize and parallelize, comparing the duration and waiting time of each process, without accumulating the duration across GPUs as model latency.
- Use the confirmed serial critical path ratio f and local acceleration s to estimate the overall acceleration as `1 / (1 - f + f/s)`. Do not directly substitute the parallel workload ratio. The final result should be based on the same conditions as the control case.

## Map observations to AIC calls

From a slow request or an iteration, align the following records. Keep unowned parts in each column.

| Data | Associated Method | Easy to Misjudge Scenarios |
|---|---|---|
| Host Scope and FX | Record phase, layer, rank, shape, and actual branches. Set `AIC_DUMP_FX` to an independent directory before importing according to [Backend](../../../../aic/backend.py), verify full and possible split graphs | Special windows may bypass regular dumps. Module names during compilation cannot distinguish between each call reusing the same graph |
| Import and Binding | Save the artifacts using `AIC_DUMP_DIR`, link to the original call, candidates, bound implementations, and fallback reasons via [compilation dispatch](../../aic-compiler-design/references/dispatch.md) | After a shape compiles successfully, runtime may still revert to the original call due to layout, resource, or weight state |
| Device events | Correlate launches, stream dependencies, graph replays, auxiliary kernels and copies. Trace the kernels in one [single-GPU MLP](examples/mlp.md) call. | Graph replay may lack per-operator CPU ranges. Shortening a kernel may only increase waiting on another stream. |

When calculating coverage, use the actual call count of the same stage as the denominator, and separately count the number of matches, successful bindings, actual executions, and fallbacks. Also, track the impact of key path durations by shape to avoid attributing all gains to high hit rates from small shapes. Remove input content, weights, and sensitive identifiers before saving the data.
