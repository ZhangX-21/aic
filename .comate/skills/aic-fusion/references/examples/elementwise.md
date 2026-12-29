# P3 residual elementwise chain with Add + Abs + Neg

## Inputs and expected groups

`(x + b).abs().neg()` with FP32 x[1024,4096] and b[4096]. All nodes share the (m,n) output domain. Expected kind is `elementwise` with members in order add, abs, neg.

## Implementation and rejection cases

1. After P0–P2 selection, [elementwise](../../../../../aic/fusion/iteration.py) starts from the available Add. External b[n] allows projection broadcasting. Both edges within the chain are read as (m,n) identity. Check the original scalar body of unary or binary generic.
2. If Add results are returned, retain the output. Abs and Neg can be grouped separately. Recheck the mapping when transpose accesses are added. Indirect reads are not expanded as regular per-element accesses. For multiple inputs, judge based on the actual lowered family and backend mapping, not just parameter count.
3. In [Poly GPU mapping](../../../../../aic/targets/nvgpu/poly.py) check element-wise inlining, vectorization, writeback, and tail handling. Reuse loads and writebacks. Do not copy templates by name of Abs or Neg. Preserve operation order, NaN, and signed zero semantics.

## Validation

Execute the [common command](../validation.md). Use Profiler to verify writeback and launch outside of `test_poly_execution_with_groups`. Re-test misaligned row width, broadcasting, and extra outputs. Compare `torch.signbit` separately for results requiring distinction between positive and negative zero. Calculate bandwidth based on input, bias, and final result logic. Verify actual temporary reads/writes and kernel count.
