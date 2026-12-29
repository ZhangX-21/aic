# Diagnose operator bottlenecks from symptoms

The following checks are used to propose verifiable hypotheses. Fix shape, layout, precision, and target according to the [measurement protocol](validation.md#4-performance-measurement-protocol). Retain the control with optimization disabled.

| Phenomenon | Check First | Compare With |
|---|---|---|
| Element-wise operator re-reading the same tensor | SSA deduplication for [pointwise](../../../../aic/importer/compute.py), broadcasting mapping, and repeated inputs | Compare `x*x` with two independent inputs, checking generated loads and casts |
| Embedding after extra copy | [Gather](../../../../aic/importer/gather.py) index, view, and [Embedding template](../../../../aic/core/codegen/nvgpu/templates/embedding.py) | Keep and remove subsequent expansion respectively, check output aliasing, non-contiguous index, and tail |
| In-place RoPE becomes multiple reads and writes | Compare functionalization results and `copy_` before and after [reinplace](../../../../aic/importer/reinplace.py). | Check unrotated columns, external users, state write counts and total call time. |
| Low reduction bandwidth | Vector width, weight loading, and barrier relative position of [RMSNorm](examples/rmsnorm.md) | Compare early loading and shortening register lifetime, record occupancy, overflow, and whether re-reading occurs |
| Softmax emits extra warps | [Banker and semantic validation](../../../../aic/targets/nvgpu/common/softmax.py) | Check the consumers of MAX and SUM, and test the results on both sides of the threshold with fusion disabled |
| Quantization result occasional deviation | Rounding, extreme values, scale encoding and layout in [GroupQuant](../../../../aic/importer/quant.py) | Compare code words and effective scale bytes, single test zero value, boundaries, and non-contiguous step lengths |
| Shrunken throughput with shape transitions | [Matmul](examples/matmul/example.md) tiling, K tiling, CTA count, and tail waves | Compare actual instructions and all launches for adjacent shapes, including padding, reduction, and clipping |
| Inconsistent selection or sorting results | Approximation function, comparison, and tie-breaking rules for [Split TopK](../../../../aic/core/codegen/nvgpu/sm100/split_topk.py) | Verify indices and weights with equal values and inputs close to the threshold |

When bit-precision is required, preserve intermediate conversions, FMA contraction direction, operation order, and special value handling. When allowing error, report both relative and absolute error. List results separately for inputs that cancel severely or are close to zero. Confirm with the caller before changing approximate mathematics or relaxing precision.
