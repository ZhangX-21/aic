# Matrix multiplication, projection and writeback

1. List M, N, K, batch, transpose, and contiguous axes. Confirm multiplication precision, accumulation, transformation, scale, and epilogue. Specify whether the entry allows temporary workspace and multiple launches.
2. Count `2MNK` useful FLOPs. For a `BM×BN×BK` main loop, estimate input bytes per stage as `BM×BK×bytes per A element + BN×BK×bytes per B element`. Account separately for packing, scales, shared memory writeback, padding and redundant loads across blocks. Use the [hardware model](../performance-model.md) to identify the limiting factor.
3. For small M or short K, first check parallelism, repeated weight reads and fixed costs. For large matrices compare [compute mechanisms](../architectures/sm100/tcgen05.md), [work distribution](../architectures/sm100/cluster.md) and [pipelines](../architectures/sm100/pipeline.md). Recompute edge tiles and occupancy after changing tile size.
4. Split-K first confirms the merge order and output contract. Use the added part and write, read, and auxiliary kernel time against grid gain. Bias, activation, and quantization are executed after full merge as per semantic requirements.

For FP32, start with the [existing Matmul experiment](../../../aic-operator/references/examples/matmul/example.md). For FP8, see [candidate ranking](../examples/fp8-gemm.md). For fused writeback, use the [three-way comparison](../examples/matmul-epilogue.md).
