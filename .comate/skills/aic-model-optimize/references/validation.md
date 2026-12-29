# Model validation and repeated measurements

Use the caller's chosen entry point, parameters and environment. If the actual workload is unavailable, continue analyzing existing data and running independent regressions. List missing entry points and settings. Keep synthetic benchmarks separate from production baselines. Do not start a service on your own.

## Controlled experiments

Follow the [shared performance benchmark](../../aic-compiler-design/references/validation.md#performance-comparisons) to fix the conditions. The model layer must also confirm the following facts.

| Problem | Observation Method |
|---|---|
| How many effective works were actually executed | Align request distribution, concurrency, batch formation, input and output lengths, cache hit, effective samples or tokens. Record errors, cancellations, timeouts, and retries |
| Did the change reach the target stage | Associate layers, branches, rank, shape, and device events. Count the number of matches, actual executions, and fallbacks. Capture kernel during path replay |
| Model quality is maintained | Compare model outputs against task metrics. When sampling has randomness, fix controllable conditions and specify statistical criteria. For training scenarios, verify backward, gradient, random state, parameter updates, and cross-step consistency |
| Can local gains be propagated | Report local calls, stages, and end-to-end metrics simultaneously. Check waiting, cross-stream overlap, parallelism skew, and new bottlenecks. Single-GPU simulation cannot prove real multi-GPU gains |
| Whether other costs are introduced | Check first-round latency, peak memory, continuous execution, mixed shapes, uncovered inputs, and slow requests. Service scenarios are compared for meeting throughput under the same quality and latency targets. |

## Report conclusions

Provide reproducible commands, data sources, and windows, configuration differences, hit coverage, per-round original measurements, and summaries, excluding keys, weights, and request contents. List targets, original values, candidate values, variations, and negative impacts by scenario. Report only measured differences when no explicit target thresholds are specified.

Distinguish between locally verified implementations, matched actual models, validated model quality, and validated target performance. Note uncovered conditions, activation scope, and revocation methods. If local acceleration does not propagate to target metrics, reorder according to the [timeline and coverage](profile.md).
