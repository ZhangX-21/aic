# Whole-graph templates and local fusion

Follow [compilation dispatch](../../aic-compiler-design/references/dispatch.md) to confirm the compilation unit and environment switches. The whole graph here refers to the FX graph or partition for a single compilation. Determine the location to modify first during debugging.

| Problem | Check location |
|---|---|
| Member not selected, conflicting ranges | [Candidates and iteration domains](iteration.md), [Registration interface](#register-a-region-rule) |
| Independent node is selected but not taken over | Whole graph coverage, local extraction, and [exact binding](../../aic-compiler-design/references/dispatch.md#exact-binding-of-a-complete-call) |
| Grouping is correct but there is intermediate writeback | Below full image template, statement mapping, and [Direct epilogue](#negative-cases-for-direct-fusion) |
| Compute and communication have stalls | Check [module orchestration](../../aic-module/references/implementation.md) for stream dependencies and reduction responsibility |

**Attention** Half-precision MLA Decode's [FX match](../../../../aic/fusion/attention.py) occurs before Region emission. It uses `AttentionContext` to perform P0 checks on the full FX function call chain. It checks twice BMM, transpose, scaling, Softmax, and shared KV slicing. It verifies inputs and outputs against original nodes. The FX role cannot be substituted by Region coordinates. The host's `module_attention` follows a separate [module binding](../../aic-module/references/implementation.md#check-existing-modules-against-real-calls).

**FP8 GEMM** [dedicated rules](../../../../aic/fusion/special/fp8.py) accept only four independent inputs, weight transposition, and a single product return. Trusted imports reuse parameter positions. Independent IR is replayed and validated by [operators.py](../../../../aic/targets/nvgpu/common/operators.py). Actual execution is bound by [tc100.py](../../../../aic/targets/nvgpu/sm100/tc100.py). The framework Block GEMM binds `BLOCK_GEMM` through existing overloads.

## Poly whole-graph templates

In [poly.py](../../../../aic/targets/nvgpu/poly.py)'s `build_gpu_module`, read `_whole_graph` first. Matchers are in [common/operators.py](../../../../aic/targets/nvgpu/common/operators.py). Check in the order of the table. Return directly after matching the whole graph.

| Order | Entry | Check Condition |
|---|---|---|
| 1–2 | `match_postmix_quant`, `match_postmix_rope_quant` | roles for mixing, inverse rotation, quantization, and two output paths |
| 3 | `match_rope` | RoPE direction or QNorm's epsilon, frequency table, and positions |
| 4 | `match_split_topk` | Output order, configuration, and binding |
| 5 | Check `match_embedding` when `st.captures` exists | If supported indirect access cannot be proven, directly reject and do not proceed to affine template |
| 6 | `match_group_quant` | FP8 codes and packed scale for the same input |
| 7–9 | `match_mhc_post`, `match_mhc_pre`, `match_hc_head` | Each has their own parameters, precision, and output sets, differing from P0's `mhc_tail` |

For example, [GroupQuant](../../../../aic/importer/quant.py) requires K to be divisible by 512 for BF16 [T,K]. The import body includes actual reduction, exponent, encoding, and packing. The `gquant:` label only indicates a candidate. `_prove` validates the current selection, reconstructing the reference computation from arguments if necessary and validating the entire graph. Check the strides, packing, and padding of FP8 [T,K] and int32 [T,K/512], see [generator examples](../../aic-compiler-design/references/codegen.md#4-trace-a-single-kernel-graph-template-with-groupquant) and [tests](../../../../tests/codegen/test_group_quant.py).

If the entire graph does not match and there are still unsupported E4M3 truncations, reject before statement rewriting. Otherwise, execute [resolve_views](../../../../aic/core/statement_lowering.py), [fuse_softmax](../../../../aic/targets/nvgpu/common/softmax.py), and `fuse_elementwise` in sequence. Then let [match_group](../../../../aic/fusion/nvgpu.py), `map_group`, and `map_stmt` select the actual implementation. Only eliminate corresponding statements when the returned spec confirms `zero_init/folds_init`, `epilogue`, or `norm`. The original addmm bias must be fully written back.

## Register a region rule

When adding a dedicated fusion with optional preprocessing, first read [HC Tail and HCA](examples/hc-tail.md).

In `aic/fusion/special/` add a new independent module, discovered on first load according to filename rules. The following is excerpted from [Indexer K rules](../../../../aic/fusion/special/indexer_k.py), with `KINDS` constants expanded for readability and `_matches` defined in the same file. New rules use their own kind to avoid duplicate registration.

```python
from aic.fusion import Priority, fuse

@fuse(pattern=("layer_norm", "rope_neox", "hadamard", "rowwise_fp8_quant"),
      kind="indexer_k_prepare", priority=Priority.SPECIAL)
def match_indexer_k(groups, ctx):
    return _matches(groups, ctx, query=False)
```

- `pattern` specifies at least two kinds. The framework looks up the chain by unique consumer. The callback receives `(groups, ctx)` and returns a boolean. Use `root` or `root_kind` for custom topologies. The callback receives `(root, ctx)` and returns a topologically sorted list of original operations or `None`. The three selectors are mutually exclusive. `root` is for import semantics. `root_kind` is for iteration category. Common categories include `contraction`, `reduction`, and `elementwise`. Selection order is described in [Priority and Conflicts](iteration.md#priority-and-conflicts).
- If the full chain and suffix share an implementation, use `optional_prefix` to declare an optional prefix. The prefix and the first kind of the required chain must differ. The registry registers two scopes at once, with callbacks, priority, and fusion kind shared. The driver tries the full chain first in original order, and continues with the suffix if the prefix has external readers. Multi-node prefixes are either fully absorbed or fully retained. The backend reads `group.children` to distinguish variants.
- For example, [HC Tail](../../../../aic/fusion/special/hc_tail.py) uses `pattern=("mhc_head", "rms_norm"), optional_prefix=("mhc_post",), kind="mhc_tail"`. The Importer provides the normalization dimension count, weights, and epsilon, checks semantic rules, and binds the single output Direct with full input order and return value verification.
- Matching functions are read-only. Use `ctx.producers(op)`, `ctx.consumers(op)`, `ctx.external`, and `ctx.chip`. Candidates are returned in topological order and must include anchors. Only terminal nodes can provide results externally. Non-P0 non-Root members are limited to element-wise operations. Gather Root allows transform.
- Optional `can_schedule` and `is_profitable` are used to determine the executability and profitability of the entire candidate. Do not disable fusion semantics solely because a single kernel is rejected when there are other compatible implementations. Both functions accept `(chain, ctx)`. By default, the corresponding checks are skipped, and profitability evidence is provided by the rule author. If not passed, the member is not occupied. The public Driver selects only mutually exclusive candidates, extracts them, and then groups them by their original coordinates. See [Conflicts and Multi-group Testing](../../../../tests/codegen/test_fusion_registry.py) for reference.
- A new kind requires corresponding backend support and actual launch validation. Registering a matcher does not generate a new scheduling algorithm. Existing generic statement-level algorithms remain at the original call site.

## When to use an optional prefix

The graph shows `A → B → C`. Determine how to represent it based on the following three questions.

1. **Can A be retained independently?** If all three exist within a single call, validate and replace the entire call. If A is an independent original node, check whether its result can serve as the complete input for the suffix.
2. **Can both scopes bind?** Verify that the suffix inputs retain the required precision, layout and arguments and that the full chain preserves A's rounding point. Share a kind when one implementation family can distinguish the variants from region members. Use a fixed chain if only the full implementation exists.
3. **Is the intermediate value exposed?** If A has external users, replace only B and C. If B has external users, a single-result closed chain must usually reject. Additional outputs require independent multi-output semantics, binding, and validation. Do not discard reads or recompute stateful nodes.

If the input has a single complete framework fusion call, retain the original call boundary according to [Indexer K/Q](examples/indexer.md).

## Negative cases for Direct fusion

[match_standalone_matmul](../../../../aic/core/contraction.py) checks zero initialization, single output, and epilogue binding with `matmul_epilogue_for`. Fully covered mm/addmm from the same import can reuse Lower operand roles. Independently or rewritten IR needs re-validation of contraction. Handled by [matmul/direct.py's _epilogue](../../../../aic/targets/nvgpu/matmul/direct.py), then scheduled by SM100 to select implementation. Current [emit_program](../../../../aic/core/codegen/nvgpu/matmul/compiler.py) only accepts SIMT or mma.sync products with no input padding, no initial accumulation, and parts greater than 1 when specifying `epilogue`. Element-wise chains are computed once by MatmulEpilogue after final reduction.

Validate three types of negative cases. Check if the original value is still available when extra consumers are retained. Validate row, column, and full matrix input mappings, and test incompatible access layouts. Use data with positive and negative parts that cancel each other to check that ReLU is not prematurely executed. Compare the original output, rewritten graph, and actual kernel called, and record the final selected path.

Record members, generated paths, actual launches, original call counts, and performance comparisons according to [fusion validation](validation.md).
