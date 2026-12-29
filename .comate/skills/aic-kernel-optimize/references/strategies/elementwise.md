# Elementwise operations, broadcasting and indexing

Fix the result stride and aliasing, compute adjacent lane addresses along each input mapping. Element-wise paths can be looked up in [scheduling](../../../../../aic/sched/nvgpu/common/elementwise.py) and [physical plan](../../../../../aic/core/codegen/nvgpu/generic/elementwise_lowering.py).

- Merge consecutive loads with wide reads and writes, covering head address offset, tail underalignment, transpose, and broadcast. Verify alignment of each input individually.
- For repeated reads of the same SSA value, first check imports and common subexpressions. For broadcast inputs, attempt register reuse. If across Warp, compare the cost of repeated reads, shared memory, and synchronization.
- Gather using real index distributions to evaluate redundancy and locality. For [Embedding](../../../../../aic/core/codegen/nvgpu/templates/embedding.py) and unfolded outputs, compare reading rows once and writing multiple copies to registers versus independent unfolding. Measure the number of WARP per block separately for few tokens.
- Record the full physical span of the row and the actual number of updated columns for in-place slicing. Compare the complete path of the newly created contiguous result followed by in-place write with the [in-place fusion](../examples/postmix-quant.md). Preserve the observation order of other columns and external readers.
