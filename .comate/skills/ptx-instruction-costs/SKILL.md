---
name: ptx-instruction-costs
description: >-
  Estimate throughput, dependency latency and pipeline contention for a mix of PTX or SASS instructions.
  Explain instruction choices, calibrate a cost model, consult A100 and B200 measurements, or rerun
  ALU, memory, MMA, TMEM, TMA and cluster microbenchmarks.
---

# PTX and SASS instruction costs

Identify the chip, actual binary, precision, data distribution and loop of interest. If you have yet to isolate an instruction-level issue, use [aic-kernel-optimize](../aic-kernel-optimize/SKILL.md) to check the execution path and bottleneck first.

## Choose evidence for the question

| Target | References |
|---|---|
| A100 SM80 | [Hardware and PTX expansion](references/hardware-model.md), [A100 measurements](references/measured-a100.md) and [raw data](assets/measurements/sm80/a100.json) |
| B200 SM100 | See [B200 measurements](references/measured-b200.md) sections 1–3 for MMA, TMEM and conversions, 5–6 for TMA and clusters, and 8 for local GEMM costs. Use [same-device measurements](assets/measurements/sm100/b200-legacy.json) for conventional instructions. |
| Compare instruction sequences | Use the [cost model and examples](references/cost-model.md) and normalize to the same work, time units and hardware scope. |
| New target, new instruction or anomalous result | Follow [measurement and calibration](references/methodology.md) and save new results separately. State what remains unknown if no comparable measurements exist. |

## From a hotspot to a conclusion

1. [Inspect the artifacts and execution](../aic-kernel-optimize/references/profiling.md) to identify actual instructions. Distinguish static disassembly, dynamic counts including loops and predicates, offline reassembly and driver JIT compilation. Check folding, expansion and slow paths.
2. Use latency for dependency chains and issue intervals for independent work. State whether each value applies per warp, subpartition, SM or CTA pair. Convert to a common scope before comparing.
3. Identify limiting pipelines, expected cycles, conditions for overlap and sources of uncertainty. Validate the change in isolation, then check correctness and timing in the actual kernel. Approximate math, reordering and reduced precision must satisfy the call contract. A microbenchmark alone cannot justify a default schedule.
