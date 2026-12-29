---
name: aic-model-optimize
description: >-
  Analyze model benchmarks, profiler tables, timelines and logs. Rank AIC optimization work by actual workload
  and critical path, estimate savings and verify end-to-end results for inference, serving and training.
  Includes SGLang prefill and decode, custom module calls in FX, ERNIE 5.5 EB_lite verify and draft graphs,
  speculative acceptance length, TP4 and TPOT.
---

# Prioritize model optimizations from measurements

Define the workload and metric to improve. For analysis requests, deliver a ranked list of hotspots, supporting evidence and testable tasks. You can analyze supplied data without a model script. If only aggregate metrics are available, identify the relevant stage first. Distinguish hypotheses from observations.

For SGLang prefill or decode, [map benchmark time to module calls](references/examples/sglang-modules.md), derive the per-rank shapes and compare implementation costs before coding.

For EB_lite or similar multi-stream speculative decoding, start with [decode analysis and service comparisons](references/examples/eblite-decode.md). Use the [offline tools](references/decode-tools.md) for existing FX dumps or GPU traces. For changes confined to a known module, start with the [integration examples](../aic-module/references/examples/decode.md).

## 1. Establish a baseline

Record versions, hardware, parallelism, precision, input distribution, concurrency, cache state, the branch actually taken and the measurement window. Choose metrics for the workload.

| Workload | Primary metrics | Example dimensions |
|---|---|---|
| Offline inference or batch processing | Batch latency, sample throughput, peak memory | Batch size, resolution, sequence length, preprocessing and transfers |
| Online serving | Request latency percentiles, throughput within the latency target, queue time | Request type, concurrency, cache hits, execution phase |
| Generative models | Time to first token, step latency, actual output throughput | Prefill, decode, speculative verification, context length |
| Training | Step time, effective sample throughput, peak memory | Data loading, forward and backward passes, communication, optimizer steps and recomputation |

## 2. Rank candidates using the data

Follow [profiling and attribution](references/profile.md) to find a stable window. Map latency or memory pressure to actual calls, shapes, data types and implementations. Keep unattributed work visible.

Separate measured time share from development priority. For latency, estimate how much earlier the workload could finish if each candidate improved. Weight per-call savings by the frequency of covered shapes and account for overlap on the critical path. Use [the MLP example](references/examples/mlp.md) to check the calculation. Analyze slow requests separately for tail latency. Report separate scenarios when weights or dependencies are unknown. Investigate queueing, I/O, host scheduling, allocation or device imbalance first if they dominate.

For shortlisted GPU calls, use the [performance model](../aic-kernel-optimize/references/performance-model.md) to estimate the room for improvement on the actual device. Compare plausible changes against the measured baseline. A gap to a hardware ceiling alone cannot predict how much time the model will save.

## 3. Turn hotspots into testable development tasks

For each candidate, separate measurements, estimates and unknowns.

| Item | Questions |
|---|---|
| Goal and evidence | Which model version, workload, metric and baseline? Which data and time window? |
| Hotspot and coverage | Which call site, frequency and input distribution? What is the denominator for time share or the lifetime at peak memory? |
| Scope | Which complete calls can be replaced? Which external outputs, state and original implementations must remain available? |
| Implementation | Which existing path, operator, fusion or specialized kernel fits these shapes? What costs would change? |
| Hypothesis | How much could the full call and the target workload improve? Which experiment could disprove it? |
| Acceptance and exit | Which workloads, metrics, tolerances, performance thresholds, fallback conditions and rollback steps apply? |

## 4. Choose the next step by optimization target

- For module binding, weights, caches, communication or execution order, use [aic-module](../aic-module/SKILL.md).
- For intermediate writes or launches between independent nodes, use [aic-fusion](../aic-fusion/SKILL.md).
- For a single operator's formula, implementation or coverage, use [aic-operator](../aic-operator/SKILL.md).
- To compare GPU designs or investigate a measured bottleneck, take the actual call, shape distribution and target hardware to [aic-kernel-optimize](../aic-kernel-optimize/SKILL.md).
- For compiler dispatch, shared interfaces or binding overhead, consult [aic-compiler-design](../aic-compiler-design/SKILL.md). Check queueing or I/O directly when either dominates.

When implementation is requested, carry forward the call, shape distribution, baseline, expected savings and validation conditions.

## 5. Verify end-to-end gains

Repeat the original workload using [model validation](references/validation.md). Check the target metric, actual coverage and emerging bottlenecks. If the workload is unavailable, limit conclusions to local results and list the model metrics that remain unverified.
