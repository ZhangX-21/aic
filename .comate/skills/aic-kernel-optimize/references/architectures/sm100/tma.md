# TMA and operand delivery

Verify the actual tensor addresses, dimension order, byte strides, Tile, Swizzle, alignment, and access direction against the [descriptor construction](../../../../../../aic/core/codegen/nvgpu/matmul/tcgen05/tensor_map.py) and [persistent main loop](../../../../../../aic/core/codegen/nvgpu/matmul/tcgen05/persistent.py).

- **Supply** Estimate the required rate per SM by dividing the actual bytes passed in for stage A and B proportion factors by the available cycles per stage. Also account for shared memory writes and MMA reads. Distinguish between L2 fetch, intra-group distribution, and bytes received by each consumer.
- **Concurrency** Estimate in-flight bytes based on target bandwidth multiplied by latency. Compare per-slot size, levels, and number of CTAs that can be concurrently resident. Check expected transaction byte count against completion signals, including paths distributed to multiple targets.
- **Boundary** validates descriptor legality, out-of-bounds read fill values, write protection, and scale indices for partial tiles. Boundary handling for data tiles cannot replace checks on other operands.
- **WriteBarrier** Establish visibility between shared memory producers and asynchronous readers according to the actual proxy and synchronization protocol. Ensure completion is sufficient to safely overwrite the buffer. The exit satisfies the caller's observation condition.
- **Binding** checks address changes, input strides, device, stream, and capture descriptor validity. Replay with the new address, compare the first encoding with the steady-state cost. Production implementation follows the [PTX handling constraints](../../../../aic-compiler-design/references/codegen.md#memory-access-and-ptx).

Historical FP8 single CTA experiments showed little gain when only loads were changed to TMA. Combining [CTA on](cluster.md) to reduce operand supply demand per SM yields more significant benefits. Start by replacing and reusing instruction changes with the same tile and load distinction.
