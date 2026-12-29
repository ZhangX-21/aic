# Instruction selection and numerical constraints

1. First confirm the allowed mathematical transformations from the actual call. Record rounding order, accumulation type, FMA contraction, TF32 permission, non-finite values, subnormal numbers, saturation, sign-zero, and NaN handling. Faster approximate functions must have corresponding contracts and check against the reference.
2. Identify hot expressions from the IR and compare them against PTX and actual SASS. Constant squares may be lowered to a generic power function. Check the equivalence preconditions for specialized multiplication, compile-time constant folding, integer division, and bitwise operations. Negative integer division, modulo operations, and overflow require specific counterexamples.
3. Estimate the [instruction mix cost](../../ptx-instruction-costs/references/cost-model.md), distinguishing throughput, dependency latency, and memory access. First check the longest dependency, then determine if vectorization or using an idle pipeline provides benefit. Processing packed instructions for two data streams also requires accounting for permutation, transformation, and odd tail.
4. For conditional branches, check each active lane in a warp. Compare uniform branch, predication, and specialized tail blocks, accounting for extra computation and code size. The participation set for barriers and collective instructions must satisfy synchronization requirements.

## Common comparisons

- Check index tie-breaking and floating-point order independently for [Split TopK](../../../../aic/core/codegen/nvgpu/sm100/split_topk.py). For each available warp reduction instruction, verify the type, operation and participation mask. Preserve addition trees where order matters.
- When comparing exact division with reciprocal multiplication, cover near-zero values, extremes, Inf, NaN, underflow and actual data distributions. Measure throughput and serial chains separately. If the precision contract rules out the change, investigate parallelism and dependency overlap.
- Use shared Builder and dialect implementations to check existing equivalent ops, inlining, and lowered products according to [generation path checking](../../aic-compiler-design/references/codegen.md#inspect-the-generation-path).
