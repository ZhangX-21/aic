# Prioritize work from an MLP timeline

The following numbers are for calculation only. Implementation entry points, hardware support, and TP4 conditions are described in the [module example](../../../aic-module/references/examples/mlp.md).

## Check the hotspot and denominator

Assume the goal is to reduce the average per-step latency of Decode. The baseline includes 100 steps with an average of 2 ms per step. On the device timeline, associate GateUp, SiTU quantization, and Down with the same MLP call using host range, layer, and emission ID. Distinguish call count from kernel count and exclude warmup and other phases. If the timeline covers only one rank, first confirm if it is waiting for other devices.

## Compare potential savings

Assume the following two categories of calls have been confirmed to be on the serial critical path. The counts in the table only include calls covered by the scheme. Local savings come from independent experiments. No model re-evaluation results are available yet.

| Candidate | Number of Coverage within 100 Steps | Estimated Savings per Call | Equivalent per Step |
|---|---|---|---|
| A, Optimize high-frequency small-batch SiTU quantization | 800 | 2 µs | 16 µs |
| B, optimize low-frequency large-batch projection | 100 | 10 µs | 10 µs |

Under these assumptions, first validate A, with an average step decrease of 0.8%. If A's savings only half fall on the critical path, equivalent to 8 µs, priority will reverse. If the goal is P99, need to return to slow request samples, unable to infer ordering from averages.

## Make the hypothesis falsifiable

1. First verify the complete boundary exposed by the host. If only the entire MLP can be replaced, A is an internal implementation change. The original MLP remains the unit for replacement and measurement.
2. Compare the quantization results, subsequent projection error, actual match rate, additional launch overhead, and full call latency between the original call and the candidate. If the bottleneck is suspected to be in the GateUp output writeback, measure an alternative approach that eliminates this writeback to confirm the user and quantization group boundaries.
3. Follow the [original load recheck](../validation.md) to verify the actual coverage count and average step change. If local savings fall within the communication wait window or the overall discrepancy cannot be distinguished from variation, retain the original path and update the ordering.
