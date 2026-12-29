# Estimating the benefit of fusion

First determine the removable intermediate results, other readers, and required rounding that must be preserved according to the [fusion process](../../../aic-fusion/references/implementation.md). Performance evidence cannot replace dependency legality.

1. For each intermediate value, list the producer writes, consumer reads, whether it is actually eliminated, and whether it adds recomputation. Reduce `2S` logical bytes when both a single write and read are eliminated. Retain the write if it still needs to be output externally. Check cache hit counts separately with counters.
2. List the active values, additional shared memory, transformations, branches, synchronizations, and tail blocks introduced by fusion. Confirm whether the original main loop can be reused and whether dedicated libraries or persistent paths lose eligibility due to new writebacks. Compare feasible partial fusions.
3. Compare the original call, executable split, and target candidates under the same load. Consider both full calls and individual launches. If large shapes save writebacks but small shapes are constrained by parallelism, use verifiable conditions to limit dispatch and test both sides of the boundary.
4. Validate gains using actual events, temporary memory, and outputs. Check [multi-kernel merge](../examples/matmul-epilogue.md) and [quantization write-back](../examples/postmix-quant.md). Follow the [fusion validation](../../../aic-fusion/references/validation.md) report and mark comparison limitations when the original implementation cannot be split.
