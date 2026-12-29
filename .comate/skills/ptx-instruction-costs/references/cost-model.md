# Estimate costs from an instruction mix

## Normalize measurement scope

Take a steady-state iteration and count the work based on the actual number of executions. Choose one of the following two metrics. If a PTX operation expands into multiple SASS instructions, the cost measured by the PTX composite sequence already includes the expansion. Do not multiply by the expansion factor again.

- The same PTX sequence, inputs, and target can directly use the measured intervals of each operation in the table for estimation.
- For known dynamic SASS counts, use the interval of corresponding machine instructions on the same hardware. If only mixed sequence measurements are available, retain the mixed items or perform additional measurements.

In a subpartition, for each execution pipeline p, `C_p = Σ_i N_i × interval_i`, accumulating only the work competing for the same pipeline. For overlapping pipelines, take `max_p C_p`. Consider the critical path based on total emission slots and dependency chains. Only when the load is evenly distributed and there are four subpartitions, divide the total workload for all SMs by four. If the distribution is uneven, take the workload of the busiest subpartition.

Shared memory, asynchronous copy, and Tensor Core costs are calculated separately based on the measurement ranges in the table. The number of bytes per SM divided by the number of bytes per SM per cycle. Cluster work is counted based on the actual number of CTA groups. `tcgen05` is emitted by the specified thread and cannot be multiplied by 32 or divided by four as a regular Warp instruction. Throughput and latency are estimated separately and cannot be directly added.

After unifying units, the overlapping phase takes the maximum of computation, emission, per-layer bandwidth, and dependency chain time as an optimistic estimate. Strictly serial phases are estimated separately and summed. Convert cycles to time using the measured clock under load, and account for warmup, draining, tail waves, and launch. Compare the prediction with the same range time, then confirm the gain according to [hardware validation](../../aic-kernel-optimize/references/validation.md).

## B200 example

In the [measurements](measured-b200.md), one single-CTA TF32 MMA with M=128, N=256 and K=8 performs `2×128×256×8 = 524288` FLOPs. A steady-state issue interval of about 128 cycles gives 4096 FLOP/cycle/SM. At that rate, 32 consecutive operations take about 4096 cycles. Count the time to complete and wait for the last operation separately. This estimate cannot predict the full GEMM time including TMA, writeback and synchronization.

## Historical A100 example

The following example uses [SM80 measured data](measured-a100.md) to explain the estimation process. Current AIC supported targets are listed in [Target eligibility](../../aic-kernel-optimize/references/architectures/sm100/architecture.md).

## Latency hiding (Little's law)

To keep a pipe busy you need `latency / issue interval` independent instructions in flight per sub-partition.

- FFMA: latency 4.2, interval 2: at least 2-3 independent FFMAs (or warps) per sub-partition.
- MUFU / POPC: latency 17-23, interval 8: about 3.
- `mma m16n8k8` TF32: latency 24, interval 8: at least 3 mma in flight per sub-partition.
- Shared load: latency 23 cycles at 1 per cycle SM-wide: about 23 outstanding warp loads per SM.
- Global memory: bytes in flight per SM = latency x bytes per clock per SM. L2: 284 x 34 is about 9.7 KB; DRAM: 533 x 13.3 is about 7.1 KB. With 8 warps per SM issuing 16-byte loads (512 B per warp instruction), that is 14-19 outstanding warp loads per SM, so a kernel with few warps and no prefetching leaves bandwidth unused.

## Worked example 1: FMA matmul tile (block 128x128, 8x8 per thread)

Per k step and warp the SASS has 64 FFMA and 4 LDS.128 (checked in the SASS dump).

- FMA pipe: 64 FFMA x 2 cycles = 128 cycles per sub-partition. The peak is FP32 FMA: 108 SMs x 64 x 2 FLOPs x 1.41 GHz = 19.5 TFLOP/s.
- Shared memory: the 4 LDS.128 take at least 4 x 4 = 16 wavefronts per warp, and Nsight Compute counts 5 wavefronts per LDS instruction on average (bank conflicts on the B operand). That is about 20 cycles per warp against 32 SM-wide FMA-pipe cycles per warp (128/4), so shared memory is below the FMA pipe.
- Prediction: FMA-pipe bound. Profile (`ncu`, 2048^3): `sm__inst_executed_pipe_fma` 74.9 % of peak, shared wavefronts 45 % of peak. Measured throughput 13.7 TFLOP/s at 4096^3 is 70 % of 19.5. The two agree; check barriers, global-to-shared fill and bank conflicts to explain the gap.
- Actionable: conflict-free B loads (interleave columns across threads) lower the wavefront count; raising occupancy or adding a second tile buffer may reduce barrier stalls.

## Worked example 2: TF32 `mma` kernel (block 128x128, 8 warps, warp tile 64x32)

Per k8 step and warp: 16 `mma.m16n8k8` and 24 scalar LDS (16 for A fragments, 8 for B). Per k tile of 32: 256 STS per block for the tile fill.

- Tensor pipe: 16 mma x 8 cycles = 128 cycles per warp per sub-partition. With 8 warps on 4 sub-partitions, 2 warps share a sub-partition: 256 cycles per k8 step.
- Shared memory SM-wide per k8 step: 8 warps x 24 LDS = 192 wavefronts (conflict-free, confirmed: `bank_conflicts_ld = 0`), plus 64 STS wavefronts (256 per k tile of 4 k8 steps), total 256 wavefronts = 256 cycles.
- Both come out at 256 cycles: at full tensor speed the shared-memory pipe would be 100 % busy. Per warp and k8 step the tile does 32768 FLOPs for 4096 shared bytes (3072 loaded by LDS plus 1024 stored by STS), 8 FLOPs per byte, while the tensor pipe consumes 1024 FLOPs per clock against 128 shared bytes per clock, also 8 FLOPs per byte; there is no headroom (10.7 FLOPs per byte if only LDS is counted). This is why moving from scalar LDS to `ldmatrix` alone does not help (same bytes), and why larger warp tiles (more FLOPs per loaded byte) matter.
- Profile (`ncu`, 4096^3, 8 warps per SM): tensor pipe active 31.9 % of peak, shared wavefronts 30.2 % of peak (ratio 0.95, matching the prediction that shared would reach about 100 % at tensor peak), warps active 12.5 % (8 of 64), long-scoreboard stall 28.9 % of warp time. Measured 41 TFLOP/s at 4096^3 versus the 156 TFLOP/s TF32 peak.
- Conclusion: the kernel is latency-bound at this occupancy (synchronous global loads, one block per SM), not pipe-bound. Next steps in order: asynchronous multi-stage global-to-shared copies (`cp.async`) so loads overlap mma, more warps or larger warp tiles to cut shared bytes per FLOP, then fragment loads with `ldmatrix`.

### Result after the fix (same kernel, `cp.async` with two stages)

Replacing the synchronous global-to-shared copy with `cp.async` (no register staging) moved the profile as predicted: long-scoreboard stall 28.9 % to 1.0 %, tensor pipe active 31.9 % to 49.5 %, throughput 41.4 to 63.5 TFLOP/s at 4096^3 (74 at 8192^3). Three stages were slower (55.5 to 56.6): the extra stage raised shared memory from 71.7 KB to 107.5 KB per block, so only one block fit on an SM instead of two (warps active 23.8 % versus 12.4 %). Pipeline depth, shared-memory footprint and resident blocks per SM have to be chosen together.

The same idea did not help the FMA matmul: register prefetch and `cp.async` hid its global latency (long-scoreboard 15 % to under 1 %) but raised registers per thread from 126 to 168-213, dropping from two blocks per SM to one, and capping registers at 128 spilled. When a change raises registers, check `ptxas -v` and occupancy before trusting the latency numbers.
