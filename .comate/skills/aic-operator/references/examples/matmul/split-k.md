# Three ways to split and synchronize K in Matmul

The path is relative to `aic/core/codegen/nvgpu/`, with the instruction backend located in `matmul/`. First confirm the actual tiling hierarchy used according to the [BackendPlan](backend.md). Then verify the following invariants.

| Tag | Responsibility and Validation |
|---|---|
| `schedule.parts` | Workspace partitions. For SIMT and mma.sync, `partition_problem` reduces K per partition and `partition_views` preserves the original row strides. The tcgen05 descriptors retain full K. Only single-CTA emission divides by partial_count. The standalone path allocates [parts,M,N] and then reduces to the logical output. |
| `geometry.distribution.split_k` | Backend-internal K split. Check grid.z, initialization and accumulation. The mma.sync workspace partition path requires internal split_k to be 1. |
| `geometry.tiling.k_slices` | Tiling slices within the same CTA must divide BK. Check thread count, scratch size, barriers, and `reduce_slices` before writeback. |

`tcgen05/lowering.lower` validates static tiling. `tcgen05/gemm.emit` also checks actual array alignment, batch, accumulation, and fusion. Single CTA uses independent products. Persistent paths determine fusion based on full writeback block. When modifying persistent templates, first check if other precision paths also call this template.

In `sm100/tcgen05_gemm_ops.py`, `emit_k_blocks` distinguishes static unrolling from runtime loops. The K groups, tail bytes, barrier parity, initial accumulation, and final completion signals for producers and consumers must align. `load_accumulator_chunks` batch reads and then waits uniformly. `wait_output_buffer` waits before overwriting. `publish_output_tile` first proxies the barrier and 128 write thread barriers, then the leader emits and commits. Revalidate the synchronization scope when changing thread roles.
