# TMEM layout and lifetime

Read the column ranges for each stage from [physical storage computation](../../../../../../aic/core/codegen/nvgpu/matmul/tcgen05/storage.py). The historical B200 model uses 128 Lane × 512 columns × 4 B, i.e., 256 KiB. Allocation is checked against the legal number of columns and actual instruction layout, not just total byte count.

1. Draw the column ranges and release events for the accumulation stage, next Tile, and scaling factor respectively. The `acc_stages`, `nsg`, and `tmem_cols` in `pair_storage` collectively determine the number of stages that can be retained in the block scaling scheme. Recalculate when BN increases.
2. Verify against [hardware operations](../../../../../../aic/core/codegen/nvgpu/sm100/tcgen05_gemm_ops.py) the allocators and deallocators, CTA groups, allocation permissions, and corresponding addresses. The group, participating threads, and lifetime of collective instructions must be consistent.
3. After MMA submission, readout is controlled by completion signals. Confirm TMEM to register load is complete before using the result. Slot reuse or release can only occur after the last access of asynchronous read/write is completed.
4. Compare the number of columns fetched each time, temporary registers, and tail latency. Increasing the readback width may reduce instructions or crowd out resident Warps. Compare the shapes, directions, and number of concurrent Warps in the [microbenchmark](../../../../ptx-instruction-costs/references/measured-b200.md).

## Row mapping for block scaling

In [load_scale_words for persistent FP8](../../../../../../aic/core/codegen/nvgpu/matmul/tcgen05/persistent.py), four K blocks share a 32-bit word. For the current CTA's 128 A rows, lane `l` of warp 3 reads relative rows `l, 32+l, 64+l, 96+l` and writes four columns by lane. For each 128-column block of B, the same word fills four columns. Check proxy visibility, warp synchronization, the layout copied to TMEM and completion conditions for both CTAs.

Assign distinct scaling factors to each row, column block, and K group. Check the four Lane partitions, K group boundaries, N tail, and CTA on both sides. Uniform scaling factors may mask permutation errors. [pack_scales](../../../../../../aic/targets/nvgpu/sm100/tc100_tma.py) can directly reinterpret aligned consecutive bytes. Copy is needed when the offset is not four-byte aligned. Count the full cost of both input types separately.
