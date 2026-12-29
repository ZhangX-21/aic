# Optimizing an individual operator

Follow the [operator protocol](validation.md) to confirm the baseline, input distribution, check against the reference, and execution path. Before selecting a plan, derive the workload and read/write operations using the [performance model](../../aic-kernel-optimize/references/performance-model.md). Design experiments for GPU kernels using the [tuning process](../../aic-kernel-optimize/SKILL.md), and validate the CPU path separately with actual SIMD, threads, cache, and device bandwidth.

## 1. Choose candidates from operator semantics

| Compute structure | First check | Suitable modifications to try |
|---|---|---|
| Element-wise, broadcasting, views | Contiguous axes, valid alignment, repeated reads of the same input, implicit copies | Merged accesses, vector width, broadcasting reuse, elimination of redundant intermediate results |
| Reduction, Normalization | Preserve axis parallelism, reduction length, number of reads, local state size | Reduction tiling, intra-group merging, register residency, trade-offs of re-reading and synchronization |
| Matmul / BMM | M/N/K, batch, input direction, accumulation precision, occupancy, and tail wave | instruction selection mechanism, tiling, pipeline stages, persistence, Split-K and epilogue |
| Quantization, Gather, Data Reordering | Index Locality, Packing Overhead, Scale Step, Downstream Layout | Merge Reads/Writes, Vectorized Packing, Let Producers Write Consumer-Expected Layout |

The computational structure is not uniquely determined by the bottleneck. Large matrix multiplications may be limited by compute power, while small M projections may be constrained by weight access or parallelism. Element-wise operators with exp and division should check instruction throughput and dependency chains.

## 2. Derive the schedule from the main computation

Take RMSNorm with reduction along `[M,N]` and broadcasting as an example. The statistics are the scheduling root. First, check the producer's access mapping to this range. Track all consumers of the normalization result. Then select which part of the computation shares the tile.

1. **General Scheduling.** M determines the number of rows that can be processed independently. N determines the work and local state per row. Choose the number of rows per tile, reduction splitting, vectorization, unrolling, and reload strategy. The initial value is applied once. Sharded results are merged in the allowed order. Final normalization can only use complete statistics.
2. **Physical layout.** Specify how inputs are read. Specify where intermediate results are stored. Specify how reduction results are broadcasted. Specify whether outputs meet downstream strides. Retain visible BF16 rounding points. Multi-stage computation allows multiple scheduling roots.
3. **Target Mapping.** SIMT targets compare thread-level accumulation, warp, block, and cross-block tiling by scale. Targets supporting cluster can also evaluate cross-CTA collaboration, which requires backend and synchronization support. SIMD targets may consider vector tiling, horizontal reduction, and multi-kernel merging. These are candidate designs, and the specific usable set depends on the current backend.
4. **Resource Check.** Estimate thread count, temporary space, shared memory, synchronization, and tail blocks based on the plan. Verify registers, spills, residency, and instructions using the actual compiled result. If local state cannot fit, compare the results after discarding, recomputing, reloading, partial write-back, or reducing the tile.
5. **Use measurements to refine selection.** Eliminate invalid candidates first, then rank the rest with existing heuristics or cost estimates. Benchmark promising variants on key shapes. If specialization loses, narrow its scope or retain the original implementation. Avoid duplicating a generator for each shape.

Compare the current [Reduction schedule](../../../../aic/sched/nvgpu/common/reduction.py) and [physical plan](../../../../aic/core/codegen/nvgpu/reduction/lowering.py). `ReductionSchedule` includes width, threads, and splits. RowPlan and ColumnPlan are validated separately. New reductions should prefer reuse of the load, fold, write, and normalization callbacks from [ReductionBody](../../../../aic/core/codegen/nvgpu/reduction/kernel.py). The new merging algorithm must also check the state representation, combination order, and special values and cannot simply replace the last instruction.

### Test the derivation with reproducible experiments

- [RMSNorm](examples/rmsnorm.md) starts with a reduction followed by element-wise writeback, preserving the computation. Compare merged versus separate execution. Modify only the number of tiles per thread. Compare against `RowPlan`, kernel count, cold-warm cache latency, and ULP.
- [Matmul](examples/matmul/example.md) fixes M/N/K, TF32 permission, K tiling, and pipeline stages, then changes M tiling first. Compare with the existing standalone program and separately record MMA type, workspace, and measured speed. The next step changes multiple variables simultaneously, so it cannot be attributed to a single instruction.

## 3. Decide whether Direct is needed

First, distinguish between path miss, poor candidate selection, and limited expression capability based on [implementation selection](../../aic-compiler-design/references/dispatch.md#choosing-an-implementation). Use the same input to recheck the actual dispatch, physical plan, launch count, and workspace. Then validate the gap using the [matrix multiplication case](examples/matmul/single-mm.md) comparison method.

Candidate cache keys must cover targets that change selection or emission results, shapes, precision allowances, layouts, alignments, fusion ranges, workspace permissions, and configurations. Revalidate cache validity when the compiler or key templates change. Address binding and stream lifetimes are managed separately. Heuristics, search, automatic timing, and manual overrides' actual supported ranges are verified per family.

## 4. Review options and affected callers

When adding scheduling options, check the fields in `aic/sched/ir.py`, the parsing in `aic/sched/lower.py`, the constraints, candidates, and compilation cache keys in `aic/sched/state.py`. Add legal, conflicting, and boundary tests using `tests/test_sched.py` and `tests/test_sm100_matmul.py`. GPU resources and measurement criteria are in [Hardware Validation](../../aic-kernel-optimize/references/validation.md). Select adjacent negative cases from [Operator Behaviors](findings.md).
