# SM100 producers and consumers

Take the [continuation main loop](../../../../../../aic/core/codegen/nvgpu/matmul/tcgen05/persistent.py) as an example. First mark the input ring, scaling factor ring, and accumulator ring. For each stage, mark the producer, consumer, wait phase, arrival count, and exit condition. Distinguish the responsibilities of threads, Warp, and CTA pairs.

| Role | Main Constraints | Performance Checks |
|---|---|---|
| Load | [TMA](tma.md) address, transaction bytes, empty slots, data ready | Can producer start early, does load overlap with main loop |
| MMA | Launch CTA and threads, instruction groups, input availability, submission and release | Is there avoidable serial waiting on the critical path |
| Scaling factor | Shared memory and [TMEM](tmem.md) column mapping, copy completion | Whether the next group can be prepared in advance, and whether additional slots occupy accumulators |
| Epilogue | Completion signal, rounding and layout, writeback and buffer reuse | Whether it overlaps with the next Tile, whether it increases readback, register, and tail cost |

In the historical B200 FP8 4096³ comparison, moving some scale waits to producers that can run earlier increased throughput from approximately 2603 to 2727–2774 TFLOP/s. Before migrating this approach, verify arrival count, read-write visibility, and stage wrap-around correctness. Do not remove memory order, barriers, or submissions based solely on old measurements.

When referencing CUTLASS examples or other standalone implementations, record the version and Tile, Cluster, data types, output precision, and persistence strategy. Introduce one mechanism at a time and verify the [actual kernel](../../profiling.md), avoiding attributing all library-to-end-to-end differences to a single instruction.
