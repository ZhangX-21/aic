# LayerNorm primitives

## Choose an entry point from the call contract

[Normalization implementation](../../../../../aic/importer/norm.py) groups LayerNorm and RMSNorm together. `_norm_args` validates inputs, static positive integer normalization suffixes, and optional weights. LayerNorm also checks the types of bias, epsilon, and affine parameters. The actual ATen overload takes precedence over checking the AOTAutograd graph.

| Entry point | CUDA inputs and affine parameters | Output |
|---|---|---|
| `torch.ops.aten.layer_norm.default` | FP32, BF16, or FP16, weight and bias can be omitted separately, with the same type as input when provided | y has the same type as input |
| `torch.ops.aten.native_layer_norm.default` | same as above | y, mean, rstd, last two are FP32, reduction dimension preserved as 1 |
| `aic.importer.norm.layer_norm_fp32` | BF16, two FP32 affine tensors with the same shape as the normalized suffix | FP32 y, retains dedicated square sum FMA and rounding order when two-dimensional wide 128 and affine is vector |

The standard CPU entry point currently supports only FP32. The current Importer rejects low-precision CUDA inputs paired directly with FP32 affine vectors. Leave unsupported precision combinations to the framework. Preserve ATen return types even when internal functions have different output contracts.

## Shared computation and backend selection

1. Three entry points share `op_kind="layer_norm"` and `_layer_norm_body`. Record reduction axes, accumulation precision, and epsilon, preserving their respective origins. The standard entry supports any non-empty static suffix, with shape and type directly read from the tensor.
2. FP32 computes the mean and centers the data. Calculate `rstd = rsqrt(sum((x - mean)²) / N + eps)` using the overall variance. The standard path uses multiplication and addition reduction. FP32 output variants determine the normalization suffix based on the weight shape. Only the two-dimensional wide 128 and vector affine cases retain fused multiply-add. Rounding occurs after affine computation is complete based on the target type. RMSNorm skips the centering step and retains its own computation kernel.
3. Single-axis reduction can use typed row reduction. For multi-axis or other reductions that can only read dense FP32, [GPU mapping](../../../../../aic/targets/nvgpu/poly.py) uses `_can_inline` to limit element-wise inlining, preserving necessary type conversions. Confirm actual compilation match to avoid misjudging eager check against reference as backend supported.
4. [Indexer K](../row-operators.md#independent-computations-in-indexer) uses the third entry. Ordinary LayerNorm does not inherit the M upper limit, page writing, or device restrictions from Indexer.

## Validation

Run the following checks from the repository root. CUDA examples require a supported GPU.

```bash
python -m pytest -q -rs tests/codegen/test_layer_norm.py tests/codegen/test_importer_compute.py tests/codegen/test_row_contracts.py
```

[Focused tests](../../../../../tests/codegen/test_layer_norm.py) cover different normalized suffixes, constant rows, optional affine parameters, keyword arguments, invalid arguments and the order of all three outputs. For internal functions, also check [Indexer K tests](../../../../../tests/codegen/test_indexer_k_fusion.py) to rule out false matches across variants. Measure cold and warm latency and bandwidth on representative shapes separately.
