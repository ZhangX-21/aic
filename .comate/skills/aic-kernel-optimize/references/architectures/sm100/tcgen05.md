# Choose an MMA path

Follow the [actual target](architecture.md) and eligibility checks for the current computation family to determine operand types, accumulators, and precision. Check [TF32 Lowering](../../../../../../aic/core/codegen/nvgpu/matmul/tcgen05/lowering.py) and [FP8 Tile](../../../../../../aic/core/codegen/nvgpu/matmul/common/fp8.py), and handle input alignment, edge tiles, scaling, and epilogue separately.

| Path | Suitable for Comparison | Key Cost |
|---|---|---|
| [Warp MMA](../../../../../../aic/core/codegen/nvgpu/matmul/mma_sync) | Small M/N/K, insufficient grid, high launch cost ratio | Fragment loading, registers, thread mapping, and K expansion |
| [Single CTA](../../../../../../aic/core/codegen/nvgpu/matmul/tcgen05/single_cta.py) | Narrow matrix, requires more independent tasks | Independent supply, TMEM fixed overhead and tail blocks |
| [Continuation CTA](../../../../../../aic/core/codegen/nvgpu/matmul/tcgen05/persistent.py) | Large matrices, cross-CTA shared operands, multiple tiles can be pipelined | Minimum residency group count, synchronization, input supply, and draining |

Use the [measurement table](../../../../ptx-instruction-costs/references/measured-b200.md) to extract the emission interval and completion tail based on instruction shape. Historical single CTA TF32 with M=128, N=256, K=8 measured 128 cycles, while N reduced to 32 still took about 45 cycles. Narrow blocks help improve grid coverage but may also reduce effective throughput per instruction. Different formats are converted using actual K step sizes.

Check the final target instruction, shared memory descriptor, initiator, [TMEM completion](tmem.md), and writeback. Do not rely solely on the schedule name. Existing [TF32 emission](../../../../../../aic/core/codegen/nvgpu/matmul/tcgen05/gemm.py) and [FP8 emission](../../../../../../aic/core/codegen/nvgpu/matmul/tcgen05/fp8.py) have different input paths.
