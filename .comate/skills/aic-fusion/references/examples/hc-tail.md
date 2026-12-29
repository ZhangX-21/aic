# P0 specialized fusion for HC Tail and HCA

First, answer this question. **Can the remaining computation after removing the prefix directly consume tensors already provided by the original graph and independently replace the full original call?** If yes, and if both scopes share the same computation semantics and backend implementation, refer to HC Tail. If these steps are only visible within a single fused call, retain the entire call's replacement boundary, refer to [Indexer K/Q](indexer.md).

## Determine the scope from actual consumers

SGLang's HC Tail includes two independently callable Custom Ops and a weighted RMSNorm. Begin by checking the boundaries against the FX graph captured from the target model. The arrows in the table below show tensor dependencies.

| Original graph state | Range of handling | Original graph responsibility |
|---|---|---|
| Post → Head → RMSNorm, two intermediate values are not read externally | Post → Head → RMSNorm | Read final output |
| Post is used by `pre_hc_head = post.flatten(1)` | Head → RMSNorm | Execute one Post, retain flatten and original output order |
| The graph input is already a four-way mixed result | Head → RMSNorm | Provide mixed result |
| Head output is read by other nodes | Both candidates are rejected | Execute original chain, retain all reads |
| The auxiliary branch only reads Post's inputs | Based on the actual user of the intermediate value | The auxiliary branch executes independently, preserving dependencies and return locations |

Check bare Triton launches, decomposed RMSNorm and identically named operators with different formulas separately. Here Head computes `rsqrt(mean + norm_eps)`. The `eps_outside_sqrt` variant of [standalone hc_tail](../../../../../aic/module/mhc/hc_tail.py) computes `1 / (sqrt(mean) + norm_eps)`. Use an epsilon large enough to distinguish the results and preserve BF16 rounding in Post and Head.

## Implementation order and source references

1. **Import semantics.** [mix.py](../../../../../aic/importer/mhc/mix.py) imports two Custom Ops into Linalg, preserving `op_kind` and scalar parameters. [norm.py](../../../../../aic/importer/norm.py) provides `weighted`, `normalized_rank`, and `eps`. Only the entry for overall candidate attempts is allowed to use `fusion_only=True`, preventing it from being taken over by regular partitioning alone.
2. **Describe the candidate.** Refer to the excerpt below and the [actual rules](../../../../../aic/fusion/special/hc_tail.py). Callbacks only read the enabled strategy, import source, and operator semantics. Operator role, parameter order, and outputs cannot be inferred solely from kind.
3. **Select Scope.** [Registry](../../../../../aic/fusion/registry.py) registers two scopes with different starting points. [Driver](../../../../../aic/fusion/driver.py) selects non-overlapping valid candidates in topological order. The prefix is optional overall, and the mandatory chain must have at least two nodes. The prefix and the first kind in the mandatory chain must be different. Whether to retry with a smaller scope after backend binding failure depends on the calling entry point. It cannot rely on the registry to automatically retry.
4. **Binding implementation.** [Backend](../../../../../aic/backend.py) checks exclusive reads and side effects on the original node, extracts candidates, and reimports them. [ImportTrace](../../../../../aic/importer/driver.py) checks the input order of single-output chains, operand dependencies, and return values. [compile_mhc_tail](../../../../../aic/targets/nvgpu/sm100/hc_tail.py) determines whether Post is included from `group.children[0].kind`, and checks eight or five inputs accordingly. Hardware, shape, and resource limits are left to implementation and [scheduling](../../../../../aic/sched/nvgpu/sm100/mhc/tail.py).
5. **Keep fallback.** Only replace successfully bound original calls. Continue executing original FX if not covered. Propagate errors upward after launch to avoid replay. When `AIC_HC_TAIL=1` and `AIC_DISABLE_PASSES` is not disabled for `hc_tail`, Direct requires compute capability 10.0, 1–16 tokens, four-way hybrid, hidden dimension as a multiple of 256 and no more than 8192. Other modules should decide eligibility based on their own performance data and capabilities.

```python
@fuse(pattern=("mhc_head", "rms_norm"), optional_prefix=("mhc_post",),
      kind="mhc_tail", priority=Priority.SPECIAL)
def tail(groups, ctx):
    rms = groups[-1]
    return (hc_tail_enabled() and ctx.trace is not None and len(rms.results) == 1
            and ctx.attr(rms, "weighted") == "true" and ctx.attr(rms, "normalized_rank") == "1"
            and ctx.attr(rms, "eps") is not None)
```

## Applying the method to HCA

First read [HCA call entry](../../../../../aic/module/hca/hca_input.py) and [HCA existing P0 rules](../../../../../aic/fusion/special/hca_input.py). Handle according to actual calls in three categories.

| Scenario | Implementation Suggestion | Must Prove |
|---|---|---|
| `hca_kvgate`'s `hca_promote → hca_dot`, `hca_qprep`'s `mla_inv_rms → hca_qrotate` | Retain existing fixed chains and validate with `equivalent_module`. First check if the caller independently provides intermediate tensors | This is an internally constructed full computation graph. Currently, each chain removes the first element, leaving only one operator, so optional prefixes cannot be directly applied |
| Future independent producer discovered before full QPrep | Keep QPrep as is. Confirm producer is an independent FX call. Extend candidates to fully cover it with QPrep. Ensure backend can handle both inputs before considering optional prefix | Preserve producer when externally reading its output. Validate input roles, normalization, rotation, and rounding separately for full scope and original QPrep scope |
| `hca_write`, `hca_store`, cross-stream or communication path | Preserve existing structure validation and state boundaries. Pre-check cache index, aliasing, device, events, and resources, and perform necessary bindings before writing | Reject path has no additional writes, original call executed once. Match path compares full cache, unwritten locations, event order, and behavior per rank |

## Validation checklist

- Record the target Module, original call, external users of each intermediate result, visible writes, minimal fallback range, and original execution time.
- Check against [registration test](../../../../../tests/codegen/test_fusion_registry.py) and [HC Tail test](../../../../../tests/codegen/test_hc_regions.py) to cover full chain, suffix, external read, order change, same shape different semantics, binding rejection, cold capture, and launch failure. Assert selected members, actual launch count, output, and original call count separately.
- Add [input path regression](../../../../../tests/codegen/test_hca_input.py) to HCA, checking the state according to [module state and fallback validation](../../../aic-module/references/validation.md) when involving caching or multi-streams. Re-test the critical path with the user-specified actual model load and report functionality, true matches, and performance separately. The synthesized graph and single-GPU results of HC Tail cannot demonstrate the performance gains of HCA.
