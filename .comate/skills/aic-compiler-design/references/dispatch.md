# FX compilation, dispatch and fallback

This guide follows the compiler's call order. Paths are relative to `aic/`. See the [stage contracts](contracts.md) for handoff conditions and the [source layout](source-layout.md) for device implementation ownership.

## Choosing an implementation

Except for explicit library calls, the Importer expresses real computations using Linalg. When developing new implementations, evaluate Poly against existing templates and verify dependencies, mappings, layouts, and performance. Direct can bypass polyhedral analysis but still extracts the problem and matching conditions from the same semantics. The table below is for development selection. The order of attempts during compilation is described in the next section.

| Evidence | Next step |
|---|---|
| Poly selects a poor candidate | Adjust the candidate, layout or backend within the family. Compare the old and new plans on identical Linalg first. |
| AIC misses the target call or falls back partway through | Fix import, matching, partitioning or binding and establish a new performance baseline. |
| Poly cannot readily express the required coordination or data flow, or a measurable gap remains after targeted tuning | Match Direct on the same Linalg. Document the limitation, specialized algorithm, supported cases and fallback. Include all launches and workspace costs. |
| Two paths generate the same physical plan and code | Prioritize checking compilation, binding, caching, and scheduling overhead, and report initial and steady-state performance separately |
| Specialized implementation benefits only certain shapes | Use measured conditions to protect the selection logic, add thresholds on both sides for regression. Other shapes retain original candidates or library |

Single operator implementation and performance experiments are described in [Development Guide](../../aic-operator/references/implementation.md) and [Optimization Methods](../../aic-operator/references/optimization.md), respectively.

## 1. From FX to the device

The [public entry point](../../../../aic/backend.py) usually calls `_fw_compiler` through AOTAutograd. It can call `_fw_compiler` directly to preserve Indexer when `AIC_COMPUTE_REGIONS=1`, there are no extra keyword arguments, no input requires gradients and every node except placeholders and outputs is a function call. The target sequence must be exactly `K_TARGETS` or `Q_TARGETS` followed by two `operator.getitem` calls.

```text
backend._fw_compiler
  ├─ AIC_EAGER=1 → dump original graph → original gm.forward
  ├─ HC Tail enabled and fusion_only nodes present → compile_special_regions → replace original calls after successful binding
  ├─ importer.reinplace.reinplace → copy and rewrite as needed → dump full candidate graph
  └─ backend._compile if whole-graph compilation is allowed
       check inputs and device → importer.driver.import_fx → MLIR + output shapes
       ├─ CPU → targets.cpu.program.compile_cpu → compile_kernel → runtime.CompiledKernel
       └─ CUDA → optionally write 0_input.mlir → read_linalg (P0–P3, generalization, extraction) → core.linalg.Program
            ├─ non-poly mode → compile_direct(program, inputs) → return on success
            ├─ ordinary graph with multiple groups including P0 → _compile_regions → complete local Direct regions + outer FX
            ├─ skipped or no match → bind_poly → registry poly entry → GpuProgram(program, out_shapes)
            │    specialized graph or targets.nvgpu.poly.build_gpu_module → ISL checks and in-graph scheduling
            └─ Poly also declines → try the elementwise suffix after the original matmul / addmm if eligible
  Whole graph declined → bind independent calls and partitions on the original graph → apply matches together or return the original gm.forward
```

**CPU Poly.** When inputs or outputs contain BF16 or FP8 E4M3FN, the CPU entry rejects compilation. The default is `base`. Setting `AIC_SCHEDULE=poly` causes `targets.cpu.program.poly_schedule` to parse read-only slices before ISL dependency analysis. `core.codegen.cpu.emit.emit_function` binds function arguments and temporaries within this emission, copying outputs by actual type. CPU multi-statement and GPU single-statement share `IslEmitter` in `core/codegen/isl_ast.py`. Direct returns of slices that cannot be bound raise `PolyUnsupported`, which `compile_kernel` passes the original MLIR to `CompiledKernel` for compilation. Validation directly tests the output of `poly_schedule`, also testing fallback, see [CPU Poly regression](../../../../tests/codegen/test_cpu_poly.py).

Forced eager execution returns the original `gm.forward` immediately. Otherwise `importer.reinplace.reinplace` checks the in-place rewrite flag, functionalization and copy nodes. With no match, it reads the original graph directly. With matches, it copies the Graph at most once and reuses weights, buffers and submodules. The full dump records the whole-graph attempt. An unbound reinplace rewrite does not take effect alongside other partitions.

If `hc_tail_enabled()` is true and the graph contains a `fusion_only` node, `_fw_compiler` returns the graph processed by `compile_special_regions` immediately, skipping normal whole-graph and partition attempts. The host can also invoke this entry point explicitly before AOT decomposition. It handles only registered single-output P0 windows. All other nodes remain in the original graph. See the [HC Tail example](../../aic-fusion/references/examples/hc-tail.md).

After whole-graph rejection, `importer.registry.module_bindings` matches independent model calls on the original nodes. `_partition_runs` forms consecutive partitions in original order without crossing opaque calls or writes. Extract each partition once and use the same ordered inputs and outputs for binding and rewriting. Regions and partitions share `_rewrite`. Build a replacement graph only when a binding succeeds. The split dump records the chosen mixed graph. If all candidates decline, return the original method. Propagate execution failures.

## 2. Decorator registration and import

`importer/__init__.py` imports the category module. `importer.registry.lookup` parses registered FX targets, returning an immutable `OpSpec`. Regular operators and standalone model calls share a single registration, exact lookup, and duplicate check. Specific overload objects and their full names are considered the same target. Duplicate registration raises ValueError. The entire group fails without partial results.

| Capability | Registration Method | Selection Criteria |
|---|---|---|
| Compute Import | `@lower(target)` | `lowering(target)` returns a specification containing `fn` to participate in Linalg import and regular partitioning |
| Only model binding | `@register(target, name="mlp_module")` | The binding function receives the original FX node and returns the full model entry point or `None`. The target and its result index are not part of the regular computation partition. |
| Simultaneously supports | `@lower(target, bind=resolve)` | Prioritize whole-graph compilation, fall back to model binding if rejected, and exclude independently handled nodes from partitioning |

The framework schema can be loaded after AIC. Fully qualified names are registered via `namespace.op.overload` and queried node by node without caching failures. `AIC_DISABLE_PASSES` can disable individual binding and whole-graph rewriting by name. `fusion_only=True` allows import only when a Region is explicitly requested. See example in [module integration](../../aic-module/references/implementation.md).

Import formulas by checking `tensors`, `typed`, `scalar_rhs`, `body`, and multiple outputs according to [single operator registration](../../aic-operator/references/implementation.md#registration-and-input-checks). The registry behavior is validated by [Importer tests](../../../../tests/codegen/test_importer_registry.py).

### Exact binding of a complete call

Modules can be imported as pure computation graphs via `import_fused` or read IR via `read_fused`. Both use `FusionRequest(kind)` to request complete computation blocks. `complete_group` requires a single group, target kind, current member, and all statements to match. `compile_fused` uses `compile_direct(..., complete_kind=kind)` to look up exact implementations and uses `paged_store` when passing a page. Other entry points can also bind precisely using their own route after checking integrity, for example [HCA input](../../../../aic/module/hca/hca_input.py). Rejections and errors are handled according to the [original call contract](contracts.md#the-original-call-defines-the-fallback-boundary).

### Partial execution of ordinary FX graphs

When the entire graph is not taken over by Direct, there are multiple groups and P0 is present, `backend._compile_regions` copies the pure chain from original FX consumed only by the next node, checks cross-side effects, trailing consecutive getitem, and static input metadata. Re-import the subgraph and bind full Direct, replacing only the matched chains, preserving external computations and result order. Continue original GPU mapping if no local chains are taken over. If Poly also declines, `_epilogue_tails` recovers original matmul or addmm with closed suffixes from specified P1 candidates, and `_admit_tail` checks eligibility again. Synthesized graphs within modules must not go through local fallback.

## 3. CUDA dispatch

The [GPU target](../../../../aic/sched/nvgpu/target.py) accepts compute capabilities 10.0 and 10.3. Some decode implementations support only 10.0. Offline configuration still requires validation on hardware.

Use `AIC_COMPUTE_REGIONS=1` to enable supported compute regions for regular CUDA graphs. For independent imports, explicitly set `compute_regions=True`. Set `AIC_FUSE=0` or `AIC_MLIR_PRE=1` to skip region selection. Modifying the import text or enabling preprocessing will invalidate the original trace. See [Computing Region Handoff](contracts.md#passing-compute-regions-between-stages).

[read_linalg](../../../../aic/targets/nvgpu/linalg.py) reads the input once. Direct applies a specific kind of graph transformation for a single group that covers all statements. Regular requests can still query the generic implementation with `kind=None` when the full group is missing. Direct does not modify the Program. If not handled and no local replacement is applied, Poly continues to consume the same set of statements. Graph-level mappings rewrite the statements. Address-aligned variants must be rebuilt from the original text.

| Condition | Behavior |
|---|---|
| `AIC_COMPILE_MODE=poly` | Skip Direct and P0, retain P1-P3 generic grouping. |
| `auto` or `direct` | After importing successfully, attempt Direct. If Direct returns None in both modes, `backend._compile` will try local P0 or continue with Poly. |
| Direct match | Check device, type, static shape, layout, computation, and result binding. Supports FP32 standalone mm, specific matrix multiply with Bias and ReLU combination, and P0 validated Indexer K/Q dual outputs. |
| Poly | `prepare_graph` sequentially attempts FP8 GEMM, Attention, and returns a dedicated callable object upon match. The generic path continues trying [whole graph templates and statement mappings](../../aic-fusion/references/patterns.md#poly-whole-graph-templates). |
| GpuProgram | The specialized path calls `specialized` and retains the self-allocated output convention. The generic path binds buffers to function signatures and kernel arguments, checks alignment, aliasing, temporary lifetime, and copy order. |

`AIC_TILING_MODE` controls candidate policy. Direct can use ISL ranking, and Poly can select a specialized template. If `AIC_MM_COMPARE_TORCH` is enabled, check whether execution ultimately calls torch.mm. See the [Matmul comparison](../../aic-operator/references/examples/matmul/single-mm.md).

### From dispatch to binding

Check FX entry points, direct construction, independent optimization, and model module entry points against [backend responsibilities](source-layout.md#responsibilities-within-the-nvgpu-backend). Direct imports mHC and Indexer as needed based on full grouping, invoking the computation family through a registry. Poly separates the compilation of variable graphs from the execution of already bound programs. Aligned variants maintain compilation targets, tiling requests, and input/output conventions, rederiving valid access widths based on new addresses. When runtime addresses do not meet conditions, select a validated variant before writing or revert to the original call. Do not retry after launch.

## 4. Where a path can decline and how to verify it

- If `import_fx` raises `UnsupportedOp`, whole-graph compilation returns None without trying CUDA Direct. `compile_direct` returns None on rejection. The FX entry point also catches its `PolyUnsupported` and can proceed to local partitioning or Poly. If `bind_poly` returns `None` or raises `PolyUnsupported`, the backend may still extract the suffix described above from the original FX graph. Without a usable suffix, whole-graph compilation returns `None`.
- `policy.is_eager` restricts node compilation. `policy.module_mode` allows integrators to select modules by kind or path, with additional checks on model binding switches. `_AicSupport` uses a registry and eager policy, and getitem also needs to check the source. Partitioning requires available tensor metadata. Failed subgraphs retain the original execution path.
- Use `AIC_DUMP_FX` to compare full and split graphs. Use `AIC_DUMP_DIR` to check inputs and outputs. The input MLIR alone cannot confirm the final dispatch. Verify the launcher, actual computation, and outputs. Do not consider import errors, compiler bugs, or runtime errors as regular rejections.
