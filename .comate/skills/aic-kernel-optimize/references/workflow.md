# Design a testable optimization for a real workload

## Starting conditions

Record the call site, device and compilation target, M/N/K or logical axes, frequency weights, layout, strides, alignment, input and accumulator types, observable rounding, aliases and all outputs. Verify the selected implementation against [dispatch](../../aic-compiler-design/references/dispatch.md). If compilation missed the target, locate the rejection stage first. If host submission, synchronization or communication dominates, check [runtime timing](../../aic-compiler-design/references/rules.md#timing-individual-runtime-stages) and [module execution](../../aic-module/SKILL.md).

Use the original call or existing library as a baseline. Retain the current AIC path. For fusion, also keep an executable unfused control. Estimate performance separately for representative shapes, both sides of each boundary and small workloads. Avoid projecting an overall speedup without workload weights.

## Choose the next experiment

| Observation | Verify first | Change only one thing at a time |
|---|---|---|
| Low effective bandwidth, DRAM busy | Actual sector, stride, repeated reads/writes, and type conversion | Contiguous axis mapping or vector width |
| DRAM idle while L2 read volume is large | Whether multiple CTA repeatedly load the same weight | Number of rows processed by the same CTA |
| Long dependency chain, high waiting, compute units idle | Dependency chain, pending requests, occupancy, and tail waves | Prefetch distance, tiling, or register lifetime |
| Main loop near peak throughput but full call still slow | Preparation, packing, reduction, tail work and auxiliary kernels | Writeback location or workspace policy |
| Low compute and bandwidth | Gaps, parallelism, barriers, resource limits, dynamic instructions | Isolate the longest segment first, compare small and large shapes |
| Slower after adding pipeline stages or fusion | Compiled resource use and actual caller path | Keep the main loop fixed and vary only the added stage or epilogue |

## Make a decision

For each candidate, write the expected change magnitude, possible new costs, observations that could overturn the decision, and reversible switches. Choose the modification point based on [code ownership](codegen.md). Decide whether to retain it according to [validation](validation.md). Do not expand the scope when errors, shared path fallback, or gains fall within noise. Each result only describes the tested configuration.

For analysis, deliver evidence and hypotheses that still need testing. For implementation, return to the operator or fusion task and report actual matches, nearby rejected cases and regression results for callers of shared code.
