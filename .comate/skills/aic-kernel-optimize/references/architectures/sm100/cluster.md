# CTA pairs, clusters and partial waves

First determine the scheduling unit as CTA, CTA pair, or larger Cluster. Set the worker upper limit based on actual resources and cluster occupancy allowance, not just total SM count divided. Use the `occ` mode of the [Cluster measurement program](../../../../ptx-instruction-costs/scripts/sm100/cluster_bench.cu) to check corresponding grid, shared memory, and Cluster size.

On 152 SM devices, testing shows 200 KiB per block, with two blocks supporting 76 groups and four blocks only 36 groups. Merging two pairs for Multicast may reduce data fetching but also sacrifice concurrency. Compare DRAM/L2 traffic, bytes received per SM, and tail waves, and account for additional synchronization.

## Persistent kernel example

A `4096×4096` output with `256×256` tile size results in 256 tasks. Up to 76 pairs require four waves, with an average utilization of approximately `256/(76×4)=84.2%`. 64 pairs also require four waves, with each pair having exactly four tasks. Compare the actual execution time and clock cycles of both schedules. Full wave does not necessarily mean faster.

Current FP8 [pair_count](../../../../../../aic/sched/nvgpu/sm100/matmul/fp8_cost.py) and [work distribution](../../../../../../aic/sched/nvgpu/sm100/matmul/persistent.py) include a small grid half-block strategy. The first and last tasks, single-wave, and cross-wave boundaries are validated with no omissions, duplicates, or out-of-bounds. Cross-CTA shared buffer requirements ensure the target is still alive, writes are visible, and all remote accesses are completed.
