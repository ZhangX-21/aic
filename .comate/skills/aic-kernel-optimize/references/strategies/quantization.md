# Quantization, packing and scaling

Follow the [import formula](../../../../../aic/importer/quant.py), [group quantization](../../../../../aic/core/codegen/nvgpu/templates/group_quant.py), and [UE8M0 component](../../../../../aic/core/codegen/nvgpu/common/ue8m0.py) to verify the actual format. List group size, scaling direction, statistical precision, rounding, saturation, layout, effective bytes, and padding.

- Compare direct packing by the producer with separate packing. Record the flow of code words, scaling factors, packed intermediate values, consumer reordering, and alignment fixes. Fix the flow for the same group of input data when the scaling strategy changes.
- If the accumulator originally rounded to BF16 first and then computed the group maximum, preserve this rounding during fusion. Check for paired conversions, byte order, odd groupings, minima, all-zero, saturation, and near power-of-two boundaries.
- Compare the reference code with the effective scaling factor, then check the dequantization error and final output. Use different row, column, and K group tags to avoid full-scale factors masking address errors.
- [FP8 GEMM](../examples/fp8-gemm.md) verifies tensor, row, and block separately. [Postmix](../examples/postmix-quant.md) must distinguish model entry points and cannot reuse the plan based solely on matching output types.
