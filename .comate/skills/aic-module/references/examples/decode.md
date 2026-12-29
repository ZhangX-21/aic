# Troubleshooting decode modules

First confirm the call and rejection locations according to [existing module binding](../implementation.md#check-existing-modules-against-real-calls). The following investigation is based on the current implementation of the SGLang adapter in this repository. Actual services must also be compatible with external interfaces. Determine priority, collect FX or timeline, compare TPOT, and proceed to [model diagnosis](../../../aic-model-optimize/references/examples/eblite-decode.md).

## HCA streams and caches

Start at [aic_module_attention](../../../../../aic/module/hca/hca_tail.py). The shared attention entry point requires deferred reduction, compute capability 10.0 on the current device, BF16 input [M,4096] with 1 ≤ M ≤ 8 and output width 4096. Supply quantized values and scales together or omit both. When MLA is enabled, resolve the layer first. Consider HCA only if no MLA layer was selected. Each subplan still needs its own checks.

| Location | Tracing Method | Mandatory Negative Cases |
|---|---|---|
| Prepare | After setting `AIC_HCA_TAIL=1`, verify resolver, current layer, weights, workspace, stream, positions, and KV pages. Optionally use [HcaSplit](../../../../../aic/module/hca/hca_split.py) in `_prepare_split`, which requires 6 rows and batch 1 | Use other row counts, invalid page layouts, or outdated weights to check actual rejection points. Do not apply all row counts to Split |
| Input and compression | The main stream runs WQKV → `prepare_qkv` → Q up projection. The compressor stream waits for the main stream at entry. `AIC_HCA_QUP` also depends on the SM budget and warmup. `AIC_HCA_C128` controls the [compressor adapter](../../../../../aic/integration/sglang/c128_adapter.py). | Change the SM budget or page size to check plan selection. QKV preparation can fall back to the original preparation function only before its own launch. Never rerun the entire attention call after WQKV has run or a page has been written. |
| Partial and join | Mark the Q-ready event, first Partial, Gate trigger, late work on the compressor stream and CombinePush wait. Check partial results, maxima, sums, slots and counters on both the Split and host paths. | Delay the producer. Verify that every consumer has a matching producer for the correct iteration. If a hang occurs only when the waiting kernel becomes resident first, check [PDL and progress](../../../aic-kernel-optimize/references/pipeline.md#pdl-on-a-single-stream) for resource contention, lazy loading and circular waits. |
| Output | Trace Postmix Quant, WoA, the main stream waiting for the compressor and Gate streams, and WoB. Check scale layout, current weights and buffer reuse for the output plan and library path. | Change layers and weights and alternate replays. Check for stale addresses, extra copies or duplicate reductions. If an auxiliary stream speeds up, check for contention on the main stream. |

**Valuable benchmarking experiments**

- **Merge QKV Preparation with Q Projection** Historical prototype is flat in isolated testing, but becomes slower with WQKV. Keep the split chain and compare the projection's early weight reading interval. Check if fusion eliminates original overlap. Record upstream end, projection start, first dependency read, and downstream readiness. Kernel start time alone cannot prove prefetch has occurred.
- **WoA Prefetch and Gate Quantization** Optionally enable or disable prefetch, change release points, verify co-residency and repeated weight reads. After moving gate and quantization upstream, measure the upstream tail increase and WoB reduction simultaneously. Check other consumers outside the output.
- **Small M Projection** Measures the impact of changing matrix operand directions, CTA count, TMA per-transfer amount, and pipeline depth on [KvGate](../../../../../aic/module/hca/kvgate.py) and [WoA](../../../../../aic/module/hca/woa.py). Check the [SM100 instructions and participating threads](../../../aic-kernel-optimize/references/architectures/sm100/tcgen05.md) and actual SASS before increasing the auxiliary stream grid. Prototype optimal values must be re-measured with the current shape.

## MLA selection and communication

1. Check the low-latency branch, quantized inputs, positions and four streams at the [MLA entry point](../../../../../aic/module/mla/mla.py), then inspect the [actual selection](../../../../../aic/module/mla/mla_ops.py). With `AIC_MLA_TAIL=1`, an empty `AIC_MLA_OPS` selects the MlaTail projection plans. A nonempty list selects `forward_selected`. Warm up with the same layer, stream combination, row count, options, chip and Indexer policy before capture. Use [shadow](../../../../../tests/modules/mla/shadow.py) snapshots and counters in a separate correctness run. Remove instrumentation before timing. `AIC_MLA_STRICT=1` can expose rejections reported through `_note`. Check the outer call independently.
2. First validate `kstore`, `qidx`, and `kvstore` separately. Distinguish Indexer K from attention KV cache. Check [full K write and Q dual output](indexer.md), page boundaries, un-updated slots, and all ranks. When coordinating KV preparation and rotation, verify the whole-group switch in `_prepare_kv`, shared view, and pre-checks for two launches. Do not re-run the whole layer after writing the cache.
3. Align the window row, length, logits, TopK, Partial, and Combine. If TopK differs for long sequences, first compare the multisets after sorting by valid indices. Then isolate downstream errors using the same reference indices. Restore the actual order to check the original indices, outputs, and subsequent steps. Do not use equality from the sorted version to replace the original contract.
4. Hold other options fixed and compare `bmm_vc,agpush` with the same list plus `vcag`. The [fused path](../../../../../aic/module/mla/vc_ag.py) also checks weight and payload shapes, row count, head_dim=256, four ranks and total head count. Verify agreement across ranks, workspaces and head order. The fused path may skip materializing local results. Compare the full gathered output and subsequent Postmix. Inspect overlap among Gate, gather and output projection. Do not infer the roles of identically named GEMMs from launch order.

## mHC and Head

- `AIC_FUSE_MHC` controls [interlayer mHC](../../../../../aic/module/mhc/mhc.py). Identify which call owns the reduction. For a nonnegative workspace ID, install the resolver before the first call. Check the actual combination of AllReduce, Post/Pre-mix, Sinkhorn or logits, Norm and quantization. Compare `residual_out, layer_out, post_out, comb_out, q, sf` in return order. Check counters, phases, slots and ordering across ranks. A rejected call must leave communication state untouched.
- The [last HC Tail](../../../aic-fusion/references/examples/hc-tail.md) is controlled separately by `AIC_HC_TAIL`. Verify positions of Post, Head, weighted RMSNorm, middle reader, and epsilon. Distinguish single-output FX window from optional auxiliary results of [independent tail call](../../../../../aic/module/mhc/hc_tail.py). Preserve source and order when DSPARK or additional residual reads are present. Re-validate trace slicing markers after replacing inter-layer kernels.

## Dense MLP and numerical discrepancies

According to [MLP and TP4](mlp.md), determine the ownership of GateUp, SiTU quantization, Down, and AllReduce. If only FFN or MoE wrapping is exposed, first check for a separate `module_mlp` in the graph. Evaluate whether Gate/Up pairing can be expressed via descriptors. Count separately the cost of graph construction, constant residency, weight copy, and scale emission per run. Verify the total reduction count of Down with the next mHC.

| Discrepancy | A method to narrow down the problem scope |
|---|---|
| Low precision projection inconsistency | Construct probes for sequential accumulation, K-segmented merging, and warp-tree reduction for the same input. Check segment boundaries, application points of segment scales, FMA, accumulation precision, and final rounding. Validate block scaling and register-level post-multiplication separately |
| Norm, activation or quantization errors | Check the reduction tree, padded lanes, truncation and conversion order, fast math and subnormal handling. Test boundaries for `lg2.approx → cvt.rpi → ex2.approx`. Compare codes and scales separately. Do not substitute a different mHC quantization scheme. See [quantization strategies](../../../aic-kernel-optimize/references/strategies/quantization.md). |
| Single-kernel fast, whole layer slow | Compare weight prefetching, input quantization, and tail draining. Preserve upstream, successor, and parallel branches. Record extra writebacks, conversions, synchronizations, and co-residency. Evaluate net gain based on [fusion cost](../../../aic-kernel-optimize/references/strategies/fusion.md) |

Cover random values, all-zero groups, cancellation, powers of 2 and adjacent values, very large and small magnitudes, real slice strides and both sides of the supported range. For unsupported layouts, check rejection and unchanged state. Review generated code against [emission and artifact requirements](../../../aic-compiler-design/references/codegen.md#emission-and-artifact-requirements). Preserve the original precision and complete model call boundary.

## Focused regression tests

From the repository root, select tests based on changes in the [built environment](../../../../../README.md#build-from-source). Add actual replay, multi-GPU, and host original call counts according to the [module validation](../validation.md). Independent test cases do not cover all service behaviors.

```bash
source scripts/env.sh
python -m pytest -q -rs tests/codegen/test_hca_input.py tests/codegen/test_hca_core.py tests/codegen/test_hca_partial.py tests/codegen/test_hca_postmix.py
python -m pytest -q -rs tests/codegen/test_mla_selection.py tests/codegen/test_mla_tail.py tests/codegen/test_mla_fusion.py tests/codegen/test_mla_topk.py tests/codegen/test_agpush.py
python -m pytest -q -rs tests/codegen/test_mhc_ar.py tests/codegen/test_hc_regions.py tests/codegen/test_hc_tail.py tests/codegen/test_dense_mlp.py tests/codegen/test_situ_fusion.py
```
