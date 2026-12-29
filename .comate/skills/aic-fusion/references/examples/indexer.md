# P0 fusion for Indexer K and Q

Trace from [prepare_graph and prepare_q_graph](../../../../../aic/importer/mla/decode.py) to the actual output. Ordinary FX can select independent closed chains. MLA internal synthesized graphs take over according to [full call contract](../../../aic-compiler-design/references/dispatch.md#exact-binding-of-a-complete-call), with K's page writes subject to additional state constraints. To retain independent prefixes as per external users, refer to [HC Tail](hc-tail.md).

```text
K    layer_norm → rope_neox → hadamard → rowwise_fp8_quant
     indexer_k_prepare → codes, scale → two separate outputs or a paged write
Q    rope_neox → hadamard → weighted_rowwise_fp8_quant
     indexer_q_prepare → codes, weighted scale
```

## Recognition and rejection

1. Follow the [independent computation](../../../aic-operator/references/row-operators.md#independent-computations-in-indexer) to verify precision. K input is BF16 [M,128], Q input is BF16 [M,H,128], and weights are BF16 [M,H]. Rotation width is 64 for both. K is rounded to BF16 after Hadamard, while Q remains in FP32.
2. [P0 matcher](../../../../../aic/fusion/special/indexer_k.py) registers with `KINDS` and `Q_KINDS`. It checks rotation width, rounding, and argument roles. Same import uses `ImportTrace.matches_chain` to check real targets and first operand. Whole graph uses `whole_abi` to check first use order and ordered dual outputs.
3. The independent IR is rebuilt using reference text via [indexer_source](../../../../../aic/importer/replay.py) and validated structurally by [equivalent_source](../../../../../aic/fusion/common.py). Local chains extract external SSA in the order of first use. Both groups can match simultaneously, but a single local match cannot authorize full graph binding.
4. Construct adjacent negative cases. Change Q weights to [H], replace K with RMSNorm, interleaved rotation, skip BF16 rounding, or additional return of rotation results, and reject the corresponding dedicated chains. Check semantics and scheduling separately when only M is changed. For K with M=8, 9, 128, 1024, match pure graphs, but only the supported intervals can execute.

## Select an implementation and verify code generation

[Direct binding](../../../../../aic/targets/nvgpu/sm100/mla/indexer.py) checks the full group, source, shape, device, and layout. Dynamic reading and E4M3 conversion require corresponding dedicated implementations. The current Decode implementation is limited to compute capability 10.0, M of 1–8, and Q requiring 64 heads. First confirm implementation eligibility, then check offline performance qualification.

- **K** The existing [IndexerKProblem](../../../../../aic/problems/mla/indexer_k.py) records tokens, stride, page, and eps. [lower_indexer_k](../../../../../aic/core/codegen/nvgpu/sm100/mla/indexer_lowering.py) defaults to 4 warps per block, rounds up the number of blocks, and masks invalid rows in the last block. Each warp processes a row, with each lane taking 4 values. Mean and variance are reduced with a 16→1 butterfly reduction. Hadamard is performed in two levels within the lane, followed by a 1→16 cross-lane exchange. Each lane writes 4 bytes of code, with lane 0 writing the scale.
- **Q** Bind `mla_indexer_q` with `kind="indexer_q_prepare"` and `route="direct"`. Reuse K for [indexer_transform and pack_indexer_codes](../../../../../aic/core/codegen/nvgpu/common/indexer.py). Validate rounding and writeback for both chains during modification.
- **Output Boundary** The `mla_indexer_k_prepare` kernel writes E4M3 [M,128] to K and FP32 [M] with `page=None`. If the two results are only used for paged writing, check `paged_store`, argument order, warmup, and full cache against [MLA Binding and Fallback](../../../aic-module/references/examples/indexer.md). Q also verifies the argument order in host and pure graph.

## Validation

Run `test_indexer_*_fusion.py`, scheduler, and row operator tests according to [fusion regression](../validation.md#minimal-verification-commands). Check multiple groups, extra users, source invalidation, out-of-order, same shape with different rounding, and out-of-bound scheduling. Compare on real hardware for M=1, 4, 8, and out-of-bound 9. Record dual outputs, actual kernels, and [module call counts](../../../../../tests/codegen/test_mla_selection.py).

## Offline search and performance criteria

- For K compare the complete paged write. For Q compare the entire call including both outputs. Try 1, 2, 4 and 8 warps offline only. Check against the reference first, then alternate warm and cold timings. Record baseline, candidate, variability and auxiliary kernels per round. Retain the original implementation if the target is missed.
- [Policy selection](../../../../../aic/sched/nvgpu/sm100/mla/indexer_policy.py) matches by device, CUDA, operator, tensor layout, scalar, and page size. Offline policies are enabled by passing `policy_scalar` to the module. If not configured, it defaults to the standard selection. Once enabled, missing or null decisions reject binding and follow the [module contract](../../../aic-module/references/examples/indexer.md#capture-and-rejection-paths). Do not search the inference stream.
- Update the strategy, rebind, and warm up. Verify the count of original calls that did not match, the two outputs, and the full cache of K. Re-evaluate after changing devices, software, or shapes.
