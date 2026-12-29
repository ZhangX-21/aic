# From call boundaries to implementation binding

## Choose the integration point

Check if the host exposes an independent call. If only the entire module can be replaced, internal computations are only for design and compilation. Verify the importer registry and backend against [Registration and Partitioning](../../aic-compiler-design/references/dispatch.md#2-decorator-registration-and-import), [Importer Registry](../../../../aic/importer/registry.py), and [Backend](../../../../aic/backend.py).

| Observation | Access method |
|---|---|
| Existing programs simply launch, cross-stream, or synchronize sequentially | Arrange within the respective `aic/module/` subdirectory, reusing program and library calls. Framework-specific adaptations go in `aic/integration/` |
| Independent model nodes should bind to existing implementations | Use `@register` to return a callable or reject. Do not use full graph execution for qualification checks |
| FX still needs to import computation | Implement `@lower` according to [operator registration](../../aic-operator/references/implementation.md#registration-and-input-checks). Use `bind=` once to register independent bindings on the same node |
| AOT decomposition changes the boundaries of independent Custom Ops | Check the graph before decomposition. `compile_special_regions` targets only registered single-result windows, see [HC Tail](../../aic-fusion/references/examples/hc-tail.md) |
| Constructing a computation graph internally within a model call | Retain the entire original call according to the [exact binding of the full call](../../aic-compiler-design/references/dispatch.md#exact-binding-of-a-complete-call). The synthesized graph does not participate in regular FX partitioning. |
| Host has no FX | Explicitly integrate from the framework's module, operator registration, or plugin entry point. Check reachability, resource owner, and original implementation. Mark as not integrated if adaptation is missing. |

Existing variants of model logic continue to use their respective directories. Independent modeles should create a peer package under `aic/module/`, using `__init__.py` to preserve external entry points. Update the [source code index](../../aic-compiler-design/references/files.md). Hardware and layout selection are handled by the backend. Logical Problem does not retain runtime objects.

## Optional frameworks and SGLang

Basic compilation and standalone testing do not require installing SGLang. Real integration needs [compatible framework interface](../../../../docs/architecture.md#optional-framework-integrations). The framework holds schema, fake, and original call, verifying variable argument declarations, strides, and result order. Register precisely by `namespace.op.overload`, looking up packet, specific overload, decomposed ATen, or opaque launch in the actual graph. Do not infer semantics from function names or shapes.

## Check existing modules against real calls

Check [framework binding registration](../../../../aic/integration/sglang/bindings.py) first. In `_compile_partitions`, `module_bindings` resolves registered nodes and `_rewrite` installs callables. Obtaining a callable proves only that installation succeeded. For each call, verify the actual tensors, plan and original call count. To run a control, set [AIC_DISABLE_PASSES](../../../../aic/policy.py) to a comma-separated list of registered names before graph construction. Recompile after changing flags to avoid reusing an old graph.

| Framework entry and binding name | Selection versus actual call | Adjacent negative case |
|---|---|---|
| `sglang.module_mlp.default` / `mlp_module` | Install [decode_mlp](../../../../aic/module/mlp/mlp.py) with `AIC_MLP_MODULE=1`. Register layer lookup with `set_mlp_module_resolver` before warmup, resolving current weights and scale each time. Single GPU and TP4 constraints see [MLP case](examples/mlp.md) | Layer invalid, with bias, or `dep` non-empty under TP4. Let original `module_mlp` execute once |
| `sglang.module_attention.default` / `hca_module` | Install [aic_module_attention](../../../../aic/module/hca/hca_tail.py) with `AIC_HCA_TAIL=1` or `AIC_MLA_TAIL=1`. First check device, shape, and default reduction conditions. If MLA is enabled and parsed as MLA layer, enter [aic_mla_attention](../../../../aic/module/mla/mla.py). Otherwise, check HCA switch, resolver, and preparation result | Retain original call when `defer_all_reduce=False`, unsupported input, or preparation fails. Cannot launch HCA after rejection in MLA branch |
| `sglang.halops_fused_all_reduce_mhc.default` / `fuse_mhc` | Install [aic_fused_all_reduce_mhc](../../../../aic/module/mhc/mhc.py) with `AIC_FUSE_MHC=1`. Non-negative workspace ID must first parse resources, then `try_mhc` decides whether to launch. Verify six return values and their order | Retain original call if workspace is unavailable or rejected before launch. Prohibit retries after touching the communication counter |

**MLA's internal and external fallbacks** Check quantized inputs, positions, streams, low-latency branches, and warmup status before entering the module. If `AIC_MLA_OPS` is non-empty, look up [forward_selected](../../../../aic/module/mla/mla_ops.py). If empty, check the projection plan required by MlaTail. [Nested K writes](examples/indexer.md) are temporarily adapted via [patched](../../../../aic/integration/sglang/mla.py). On default rejection, fallback only to the original write of this call. In strict mode and for external cold captures, refer to [rejection path](examples/indexer.md#capture-and-rejection-paths). Use [observational helper code](../../../../tests/modules/mla/shadow.py) to verify actual data, noting snapshot timing and overhead.

**Exact Binding for HCA** The `bind` in [hca_input.py](../../../../aic/module/hca/hca_input.py) imports the synthesized graph, and `bind_rows` reads IR constructed row-wise. Both use `_select` with `complete_group` to check completeness. [implementations.bind](../../../../aic/core/implementations.py) requests `route="hca_input", exact=True`. Unbound values can be converted to `ValueError`, checking where the upper layer handles preparation failure. Do not treat exceptions after launch as rejectable preparation failures.

**HC Tail's Independent Window** `AIC_HC_TAIL=1` controls Post → Head → RMSNorm, operating independently from HCA Tail and mHC with AllReduce. Check [Special Windows and Entry Order](../../aic-compiler-design/references/dispatch.md#1-from-fx-to-the-device).

## Weights, streams and communication

- **Weights and bindings.** Use the [lifetime of internal bindings](../../aic-compiler-design/references/module.md#lifetime-of-internal-bindings) to distinguish objects confined to one call from those shared across stages. Resolve the current layer and weights even when reusing geometry. Cache keys must include all device, precision, shape, layout and semantic settings that affect selection. Refresh or reject bindings when addresses or workspaces change.
- **Caching and Multi-Streams** Mark the production, waiting, consumption, and release order. Warm up the target stream before capturing. Maintain address and resource validity during replay. MLA checks layer number, encoding, and read/write buffers before merging KV writes. Sharded writes preserve the framework's slot transitions. Nested adaptation only applies within the current call and is restored upon exit.
- **Communication** Determine whether each result is a local partial or final value. Downstream skips additional AllReduce when reduction is done. Non-linear computations depending on the final value wait for reduction to complete. Verify group, order, workspace, and eligibility decisions across ranks. See [TP4 Pre-check](examples/mlp.md).

Follow the [state and fallback validation](validation.md) to check positive and negative cases. Test the real framework separately for pre-filling, decoding, graph replay, and execution logs across ranks.
