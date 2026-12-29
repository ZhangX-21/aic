# Row operator coverage

These entry points are Python functions in `aic/importer/` bound with `@lower`. Refer to [MLA pure computation graph](../../../../aic/importer/mla/decode.py) to retain FX leaf calls and separately validate eager results, imported Linalg, and the actual generated kernel. The table lists non-empty static tensors accepted by the Importer, with inputs at least two-dimensional.

| Entry point | Inputs and outputs |
|---|---|
| [layer_norm_fp32](examples/layer-norm.md) | BF16 input, two shape-compatible FP32 affine parameters define normalization suffix, FP32 output. Two-dimensional wide 128 vector affine preserves original computation order |
| `hadamard`, `hadamard128` | FP32, the former has the last dimension as a positive power of two, the latter is fixed at 128. Normalize by length and return FP32 after BF16 rounding |
| `rope_neox` | FP32 or BF16 of [T,D] or [T,H,D], rotate first R columns, retain tail. R defaults to 64, must be a positive even number not exceeding D. FP32 tensor [L,R], int64 position [T], caller ensures valid indexing |
| `rowwise_fp8_quant` | FP32 with arbitrary positive row width, quantize last axis to E4M3FN, return FP32 scale without last axis |
| `weighted_rowwise_fp8_quant` | Weighted FP32, FP16, or BF16, broadcasted to row shape along last dimension with alignment, cannot expand row shape. Available for [M,H,D] with [H], [1,H], [M,1], or [M,H], returns weighted scale [M,H,1] |

Use `tests/codegen/test_row_contracts.py` to check numerical values, imports, invalid shapes, and Direct false positives. LayerNorm is tested separately for GPU compilation and execution. General variants involving `tensor.extract` or E4M3 are currently only validated in eager and IR, and cannot be used to claim Poly coverage. Perform [generation path checks](../../aic-compiler-design/references/codegen.md#inspect-the-generation-path) when extending GPU support.

## Independent computations in Indexer

Check the pure computation graph of [K and Q](../../../../aic/importer/mla/decode.py) for [LayerNorm](examples/layer-norm.md), [NeoX](../../../../aic/importer/rope.py), [Hadamard](../../../../aic/importer/transform.py), and [row-wise quantization](../../../../aic/importer/quant.py). K's LayerNorm additionally retains the FP64 eps parameter with computation performed in FP32. Use `linalg.index` and `tensor.extract` to express lookup and butterfly pairing, then check dynamic reads in `Stmt.captures` after extraction. The table below shows the independent numerical contracts for K variants.

| kind | computation retained per row |
|---|---|
| `layer_norm` | Convert BF16 to FP32, compute mean and centered squared sum, divide variance by 128 and add eps, multiply by rsqrt, then apply affine transformation with FP32 weights and bias. Preserve reduction order and FMA, no intermediate BF16 rounding |
| `rope_neox` | Look up positions table, first 32 cos, last 32 sin. For j=0…31 compute (a cos − b sin, b cos + a sin) for (j, j+32). First calculate sin product, then use FMA. Last 64 dimensions pass through as is |
| `hadamard` | 128-point FP32 butterfly add-sub, multiply by rsqrt(128), rounding to BF16 then expanding back to FP32. Q branch shares `indexer_transform`, with `round_bf16=False` must be retained |
| `rowwise_fp8_quant` | Compute row-wise absolute max of rounded values, `scale = div.rn(max(amax, 1e-4), 448)`. Multiply by `rcp.rn(scale)`, clamp to ±448, and encode as E4M3 with RN and SATFINITE. Return codes [M,128] and FP32 scale [M] in order |

Q path adds a leading dimension. Positions are broadcasted per token. Values remain in FP32 after Hadamard. Weight quantization returns codes and `scale * (weight.float() * factor)`. The weighted result has a last dimension of 1. During testing, check the SSA sources, shapes, and order of results from both paths. The rounding attribute of `@lower` should match the actual precision conversion.

Can multiple independent calls be combined? See [Indexer K/Q Fusion Example](../../aic-fusion/references/examples/indexer.md). For example, weights [H] can be imported via general weighted quantization, but do not meet the [M,H] contract of the Q-specific pipeline.
