# Reductions, normalization and Softmax

From [scheduling](../../../../../aic/sched/nvgpu/common/reduction.py), [lowering](../../../../../aic/core/codegen/nvgpu/reduction/lowering.py), and [emission](../../../../../aic/core/codegen/nvgpu/reduction/kernel.py), retrieve the row and column directions, vector width, thread count, and tiling. Fix the reduction initial value, accumulation type, rounding point, and final output.

| Structure | Comparison Object | Mandatory Negative Case |
|---|---|---|
| Short line | One line per warp, multiple lines per block | Fewer lines, reduction length less than warp, odd tail |
| Long line | Register preservation, re-read, local recomputation | Register spills, tail block invalid value participation, synchronization count |
| Few lines but very long | Single CTA and cross-CTA tiling and reduction | Partial sums and order, auxiliary kernels and workspace, normalization can only be performed after full statistics |
| Cross-row reduction | Contiguous column vectorization and column-wise tiling | Non-full rows, short columns, and multiple writers, initial value applied once |
| Softmax | MAX, subtract max, exponentiate, SUM, and normalization (retain or recalculate) | Large values, non-finite values, threshold sides, extra consumers, and visible type conversions |

First compare the [row reduction example](../examples/rmsnorm.md), verifying the number of reads per row, thread blocks, and actual occupancy. If the main time consumption is serial Warp reduction, check [instruction constraints](../instructions.md). Algorithm reordering requires independent high-precision reference and original implementation validation.
