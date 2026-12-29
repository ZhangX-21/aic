# Memory hierarchy and data reuse

Trace each operand's access backward from the final writeback. Use the [performance model](performance-model.md) to distinguish external minimum bytes, algorithmic additional reads/writes, and actual cache traffic.

| Phenomenon | Check and Comparison |
|---|---|
| Global read-write sectors are excessive | Draw the actual byte address of a Warp, including storage offset, broadcast, transpose, and tail predicate. Verify adjacent Lane accesses and alignment item by item. Switch vector width with fixed layout, check real load instructions against sectors |
| Effective bandwidth exceeds HBM reference value | Compare hot reads and flush reads of the same working set, separating L2, DRAM, and effective bytes. Compare reads, writes, and copies against their respective baselines |
| High L2 traffic but low DRAM | Statistically track the residency of weights with cross-CTA re-reading. Try having a CTA process multiple tokens, recording reuse of preserved registers and large grid residency |
| Shared memory throughput insufficient | Check Bank, broadcast, and tiling per actual transaction. For ordinary 32-bit words, compute `(byte_offset // 4) % 32` first. Validate vector and matrix accesses per sub-transaction. Compare resource costs of Padding, transpose, and Swizzle |
| Local Memory Increase | Check dynamic indices, cross-barrier active values, unrolling, and compiler spills. Re-test after shortening lifetime or consuming in blocks. Verify if redundant reads and synchronization are increased. |
| Large temporary data or transfer | Check for implicit tiling, packing, aliasing, cross-device copy and allocation. Verify other consumers and writeback status before merging layout transformation into the producer |

## Prove that moving a memory access is safe

Moving an independent load before a barrier may hide latency or extend register lifetimes. First prove that the address does not depend on a protected write, the pointer is valid and there are no alias conflicts. For multiple streams, async copies and shared buffers, check the [synchronization protocol](pipeline.md). Alignment may change at runtime. Test misaligned views and fallback to scalar access.

In the historical B200 HC Head case, 8192 tokens accessing the same small matrix generated approximately 2.1 GB L2 traffic and 335 MB DRAM traffic. Timing for groups processing 2, 3, and 4 tokens per tile were approximately 94.7, 88.1, and 99.9 µs respectively. This result suggests checking the balance between reuse and occupancy. The reuse count needs to be re-measured according to the current [implementation](../../../../aic/core/codegen/nvgpu/sm100/mhc/head.py).
