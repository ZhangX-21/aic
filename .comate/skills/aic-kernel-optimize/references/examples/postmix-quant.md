# Postmix and group quantization

Two entry points have similar computations. Check the actual contract first, then discuss shared implementation.

| Entry point | Required computation | Performance experiment |
|---|---|---|
| [Postmix](../../../../../aic/core/codegen/nvgpu/sm100/postmix.py) | Cross-head mixing, FP32 accumulation followed by BF16 rounding, computing statistics over 128 columns and packing UE8M0 | Compare full token vs column-wise tiling, `cp.async` movement, shared layout, and register occupancy |
| [HCA Postmix](../../../../../aic/core/codegen/nvgpu/sm100/hca/postmix.py) | Rotated positions, quantization grouped by 32 columns, scale layout, and padding | First confirm existing regular load instructions and access positions, then evaluate the cost of additional pipelines |

The [current schedule](../../../../../aic/sched/nvgpu/sm100/postmix.py) for 64 heads chooses column tiles, head tiles, pipeline depth and target occupancy by token count. Compare 8/9, 128/129 and 256/257. Record the actual plan, launches, registers, spills and full call time. Keep precision, inputs and capture method fixed.

In the historical B200 experiment with 8192 tokens, 64 heads, and 512 columns, changing the input fragment loading from direct to grouped asynchronous transfer reduced the time from approximately 318 to 169 µs, with two slots at about 162 µs. A subsequent experiment with a minimum occupancy block limit reached around 150 µs. First confirm whether long dependency waits still exist, then change transfer, slot count, and occupancy incrementally to avoid attributing multiple gains to a single mechanism.

If rotation is merged, validate that each element requiring rotation is processed exactly once, while other columns remain unchanged. Compare independent rotation followed by quantization, rotation within shared memory followed by quantization, and the original library. Check the code words, scaling factors, and all external results. Validation is described in [Plan Test](../../../../../tests/codegen/test_postmix_plan.py) and [HCA Test](../../../../../tests/codegen/test_hca_postmix.py).
