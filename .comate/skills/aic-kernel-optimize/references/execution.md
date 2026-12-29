# Parallelism, occupancy and dependencies

## Resource budget

For each CTA, record the thread count T, warp count `ceil(T/32)`, registers R per thread, and static and dynamic shared memory S. Take the minimum value among the allowed block counts for threads, warps, blocks, registers, and shared memory. For example, the register estimate is roughly `floor(regs_per_SM / (T × R))`, and the shared memory estimate is `floor(smem_per_SM / S)`. Omit unused items. Also consider allocation granularity, reserved resources, register partitioning, and per-block limits. Validate with actual compilation and occupancy data.

For independent CTAs with equal cost, use `slots = SM count × resident blocks per SM`, `waves = ceil(blocks / slots)` and `wave_eff = blocks / (slots × waves)`. For persistent kernels count tasks and actual workers. For clusters see [group scheduling](architectures/sm100/cluster.md). If work varies by block, inspect the slowest block and tail effects. Average efficiency alone cannot explain the result.

## Two kinds of stalls

- With too few warps or long dependency chains, compare threads per block, resident blocks per SM and independent work per thread. Use `dependency latency / issue interval` to estimate the number of independent operations needed to hide latency. Check eligible warps and which instructions can actually overlap.
- In steady state with small shapes, check grid coverage, launch, initialization, tail waves, and host submission. Split cost by full call comparison. Report graph replay and regular launch separately.

## Register experiments

Shorten the cross-barrier live range first. Try batch loading, reduce unrolling, and decrease per-thread tiling. When limiting registers, record spill, actual occupancy, instruction count, and time synchronously. If the original bottleneck was shared memory, register reduction may not increase occupancy. The historical mHC Pre achieved higher occupancy during long sequential chains by postponing some residual loads and reducing thread count. When reviewing [current path](../../../../aic/core/codegen/nvgpu/sm100/mhc/pre.py), split into two experiments.

Launch failure due to resource shortage should first check the maximum thread count of the real function, dynamic shared memory limit, registers, Cluster, and target. Asynchronous errors should locate the first failed call to avoid misidentifying subsequent synchronous points as the root cause.
