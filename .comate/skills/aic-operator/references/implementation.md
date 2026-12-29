# From a real call to an executable operator

Path is relative to the repository root. Sections 1–3 establish semantics and baseline. Sections 4–6 select implementation and generation paths. Section 7 compares each stage using RMSNorm and Matmul. Modify files according to actual discrepancies. Reuse existing capabilities directly if they meet the requirements.

## 1. Identify the actual workload

1. At the original call site, save the input construction, reference implementation, and output usage. For each output, confirm if there are other consumers, if it is returned to the caller, and if it shares storage with inputs. Determine if caching is written, if in-place modification occurs, or if communication is initiated.
2. Use `make_fx` to quickly inspect operators. Then use `AIC_DUMP_FX` to verify the target after AOTAutograd and FX in-place processing. Check `aic/backend.py`, `aic/importer/reinplace.py`, and `aic/policy.py`. CUDA's `aten._fused_rms_norm` is now retained in `importer/norm.py`. Upstream expanded base operators can still be imported normally. If high-level nodes are lost before entering the Importer, clearly determine which boundary to retain.
3. Collect common shapes based on model frequency, switch thresholds on both sides, and gather small batch and high throughput inputs. Record actual shape, stride, storage offset, base address alignment, dtype, device, and layout. Clearly define supported ranges for dynamic dimensions to avoid treating one-time tracked constants as permanent constraints.
4. Record the answers in the implementation notes. Missing entries affect numerical results or fallbacks. Check the caller and original library contract first.

| Project | Must answer the question |
|---|---|
| Formula and Axes | Which inputs does each output element read? Which axes are parallel, broadcast, or reduced? How are initial values, masks, and empty inputs defined? |
| Precision | What types are used for input, product, accumulation, and output? How are rounding, saturation, NaN, Inf, tie-breaking, approximate math, and TF32 handled? |
| Visible behavior | What requirements are there for the order of multiple outputs, strides, aliasing, variadic arguments, workspace, streams, state updates, and communication order? |
| Performance goals | What are the target devices and shape distributions? Are we measuring single latency, throughput, or the critical path of the call chain? Against what reference, and what is the allowed error and performance variation? |
| Boundary rejection | Which inputs are handled by other candidates, the original library, the original graph, or explicit exception handling? Who ensures the state is written exactly once? |

## 2. Establish references and baselines before choosing code generation

- In corresponding regression tests or existing reference implementations, express readable formulas. Numerical references may use high-precision computation, but intermediate rounding as specified by the framework must be validated separately. Also retain the original call or library implementation as a performance baseline, including necessary conversions, temporary buffers, and synchronization.
- Write minimal test cases and rejection cases in `tests/codegen/`. Reusable benchmarks should be placed in `benchmarks/` with fixed input generation, warming up, timing, and comparison. First confirm the baseline is reproducible in the current environment.
- **When explicitly calling a library**, validate the library's support conditions, parameters, outputs, and side effects. Record the actual library entry point and failure behavior. Directly proceed to [validation](validation.md). If there is any AIC-generated preprocessing, postprocessing, or main computation, this section still requires the following Linalg semantics.
- **When generating the implementation**, first confirm whether the current compiler already covers expression, grouping, scheduling, and emission. List the reused, modified, and new items according to [source index](../../aic-compiler-design/references/files.md). Run the minimal semantics first, keeping the old path for gradual comparison.

## 3. Specify verifiable Linalg semantics

### Registration and input checks

| Input source | Access action |
|---|---|
| Existing ATen overload | Follow the actual target in FX. Register in `aic/importer/unary.py`, `binary.py`, `reduce.py`, `view.py`, `matmul.py`, and other corresponding categories. Check `registry.ATEN` first to avoid duplicate registration. |
| Framework has custom operators | Reuse the original schema, fake, and accurate overload. Verify package loading order. Keep the original path when optional dependencies are missing to avoid generic imports depending on the entire model environment. |
| Internal pure function | Bind with `@lower(function_object, ...)`. If a synthetic graph must preserve the call as a leaf, see `torch.fx.wrap` in `aic/importer/mla/decode.py`. Verify that the target remains in the actual graph. |
| Independent testing requires simulating framework calls | Define reference, fake, and test schemas within `tests/ops/framework/` and reuse the corresponding import logic for each category. |

If a shared `OpSpec` exists, use its `register` to bind another exact overload with the same parameter contract. For example, [GroupQuant import](../../../../aic/importer/quant.py) defines `GROUP_QUANT_UE8M0`, and [test framework](../../../../tests/ops/framework/quant.py) registers test schema and corresponding targets itself. Having an import function or creating an `OpSpec` does not imply the actual framework target is bound. Use `registry.lookup(node.target)` to verify the actual graph.

In the category file, use `from .registry import lower`. When adding a new category, explicitly import it in `aic/importer/__init__.py`. ATen targets use the full `torch.ops` path. Lazy-loaded frameworks can register the full overload name. Registration capabilities are described in [Registration and Dispatch](../../aic-compiler-design/references/dispatch.md).

```python
# Assume torch.library has registered the example schema and fake implementation.
@lower(torch.ops.aic_example.square.default, typed=False, body=True)
def lower_square(region, x):
    return arith.mulf(region, x, x, x.ty)
```

- `body=True` applies to single-input, same-shape element-wise computation bodies. The general form `fn(em, node, args)` constructs IR and returns a single result value and shape. Multiple results follow the conventions in `driver.py` for tuples, `getitem`, and output layouts. Even if only one output is consumed, it should still be tested.
- `tensors` refers to the number of prefix operands subject to the check. `typed=False` limits tensor inputs of regular nodes to FP32, with matched half-precision Attention roles handled separately. `scalar_rhs=True` allows valid Python numeric values on the right-hand side, excluding bool. The function body must verify keyword arguments, type promotion, axes, broadcasting, and layout. Raise an `UnsupportedOp` with a specific reason if it cannot be represented.
- `importer.registry.lower` is responsible for FX to IR. The backend's `lower_*` handles scheduling to physical plan binding, maintained separately. The driver only handles traversal, common validation, and output assembly.

[Minimum registration exercise](../scripts/square_example.py) places schema, fake, computation, and tests in the same process, demonstrating how to register FP32 square and reject FP16. Existing ATen operators can skip defining the schema. When formally integrating, retain the responsibility boundary between category files and tests.

### Combine elementwise operations and reductions

Select category files based on mathematical semantics. The original framework manages Torch registration and fake. FX lowering is placed in `aic/importer/`. Model compositions remain in Module. See [LayerNorm](examples/layer-norm.md). Check [norm.py](../../../../aic/importer/norm.py) and [reduce.py](../../../../aic/importer/reduce.py) for actual registrations, and [compute.py](../../../../aic/importer/compute.py) for the public interface. Prefer existing Named Op when it can fully express the semantics. Single-input, same-shape simple scalar bodies can still use `body=True`. When a FX operator internally includes broadcasting, reduction, or consecutive scalar computations, implement them in the following order.

1. **Read arguments first.** [common.py](../../../../aic/importer/common.py) `fx_arg(node, index, name, default)` supports positional and keyword arguments. `tensor_arg(em, node, index, name, optional=True)` parses optional tensors into `(SSA, shape)` or `None`. Names are taken from the corresponding overload's schema, such as `input` for RMSNorm and `self` for Softmax. Refer to `_rms_args`, first validate static dimensions, precision, weights, defaults, and rejection conditions, then construct IR.
2. **Write formulas.** Tensors reuse `(SSA, shape)`. Element type is queried via `em.dtype_of(ssa)`. Public functions return the same format. The first argument of a callback is the region builder. Subsequent arguments are scalars within the current region. Direct calls to `arith`, `math` Dialect Ops return a scalar SSA. Tensor results are used for cross-region value passing.
3. **Choose writeback points.** Use FP32 in the normal path. Pass `dtype=` only when reaching the rounding boundary. For multiple results, use `tensor_tuple(y, rstd)` and retain visible outputs in schema order. For single output, return the tensor pair directly.

| Interface | When to Use | Generated Result |
|---|---|---|
| `pointwise(em, body, x, *others, dtype=..., attrs=...)` | Automatically derives static broadcast shapes, reuses `em.elementwise` mappings and transformations | Each call invokes a `linalg.generic`. Repeated SSA shares an input. Subsequent optional parameters are `None` and only passed to the callback |
| `reduction(em, op, x, dims, keepdim=False, attrs=..., dtype=...)` | Pass `arith.addf`, `arith.maximumf` or `arith.maxnumf`. Supply flags through `attrs` when needed. | Initialize sums with zero and maxima with negative infinity. Emit a fill and a reduction generic. Promote inputs to the specified accumulator type first. Check how each maximum operation handles NaNs. |
| `reduce_mean(em, x, dims, keepdim=False, then=...)` | Mean followed by other computations in the same domain, such as adding eps and rsqrt | After sum, write the divisor and `then` into the same element-wise region. If the mean itself is visible, return it separately before computing the subsequent results |

Consider an operator that subtracts the row mean and multiplies by per-column weights. Assume FP32 x of shape `[M,H]` and FP32 w of shape `[H]` with validated types and shapes. The subtraction and multiplication below share one writeback.

```python
from aic.core.dialects import arith
from aic.importer.compute import pointwise, reduce_mean

def center_scale(em, x, w):
    def scale(b, v, m, gain):
        return arith.mulf(b, arith.subf(b, v, m), gain)

    mean = reduce_mean(em, x, [-1], keepdim=True)
    return pointwise(em, scale, x, mean, w)
```

[Compositional testing](../../../../tests/codegen/test_importer_compute.py) validates the index mapping, broadcasting rejection, and CUDA numerics in the local registry for this example. The number of `linalg.generic` instances and the final kernel count are checked separately. Prohibit shortening formulas across an ATen boundary that must be rounded.

**Extension Location.** A single scalar operation can be directly passed to the constructor, such as `pointwise(em, arith.mulf, x, x)`. Multiple scalar operations are written within the same callback, as in the `scale` example above. Use `arith.const` to express constants. Different reduction states or merging rules must first define the initial value, iteration domain, and result type. Non-standard access mappings can be directly written using `linalg.generic`. Device, thread, vector width, and shape specializations are left to scheduling and code generation. The current interface targets static floating-point computation. Half-precision attention is handled according to the identified roles and corresponding node types. It cannot be used to infer arbitrary FP16 reduction support.

### Preserve high-level semantics and expand as needed

1. Prefer to retain Linalg Named Ops with clear mathematical semantics that are consumable downstream. For example, `aic/importer/matmul.py` uses fill and matmul to express initial values and contraction. Restore high-level patterns only if data flow, precision, and consumers all meet the requirements when the upstream has been decomposed.
2. When using `linalg.generic`, clearly specify the indexing maps, iterators, initial values, computation body, and yield for each input and output. Broadcast projections to corresponding input axes. Explicitly provide reduction axes and initial values for reductions. Complex computations can be expressed using multiple real Linalg operations. Preserve intra-group dependencies, intermediate type conversions, and all visible outputs.
3. High-level composite operators should retain the original boundaries for matching. Decompose only when iterative domain analysis, local fusion, or general fallback is needed. If structured extensions are introduced, specify validation rules and provide a complete Linalg semantic expansion first. Explicitly model or retain library boundaries for side effects that cannot be expressed. Prohibit using fake constant outputs, irrelevant computations, or standalone `aic.tag` to replace real semantics.
4. Use `import_fx` to check the input and target output memref. After `ir.Module.parse` and `operation.verify()`, check the actual computation body and access relations. When executable, use the generic path for check against the reference. IR structure validity alone cannot prove correctness of computation.

For example, in [Softmax](../../../../aic/importer/reduce.py), `_softmax` checks `half_to_float` and passes the axis, while `softmax` validates and normalizes the static axis. The following is the computation function in this category's file. `d` is the normalized axis, `tag` uses the same group of numbers, and `dtype` comes from the input. `native=True` preserves the native computation type of this path.

```python
def softmax(em, x, axis):
    rank = len(x[1])
    dtype = em.dtype_of(x[0])
    if type(axis) is not int or not -rank <= axis < rank:
        raise UnsupportedOp("softmax requires a valid static axis")
    d = axis % rank
    prefix = "softmax" if d == rank - 1 else f"softmax{d}"
    group = em.n

    def tag(role):
        return {"aic.tag": asm.string(f"{prefix}:{role}:{group}")}

    def shifted_exp(b, v, m):
        return exp_approx(b, arith.subf(b, v, m, v.ty))

    maximum = reduction(em, arith.maximumf, x, [d], keepdim=True, dtype=dtype, attrs=tag("max"))
    exp = pointwise(em, shifted_exp, x, maximum, dtype=dtype, native=True, attrs=tag("exp"))
    total = reduction(em, arith.addf, exp, [d], keepdim=True, dtype=dtype, attrs=tag("sum"))
    return pointwise(em, lambda b, e, s: arith.divf(b, e, s, e.ty), exp, total, dtype=dtype, native=True, attrs=tag("div"))
```

Keep one copy of the exponential tensor shared by the sum and division. `unary.exp_approx` uses the existing `exp2(x × log2(e))` implementation. Use it only if the computation permits that approximation. Use the prefix `softmax` for the last axis and `softmax{d}` elsewhere. Check row length and consumers in `targets/nvgpu/common/softmax.py:fuse_softmax`. Also test half-precision graphs in `fusion/attention.py`. Run the [validation script](validation.md) on both sides of the `softmax_fits` boundary and with `AIC_SOFTMAX=0`. Preserve the full computation when the rule declines.

## 4. Expose optional operator boundaries to the backend

**Declare the region.** Use `op_kind` for stable semantics and `family` to let general rules identify a `contraction`, `reduction` or `elementwise` family. Use `region_if` to limit wrapping and `semantics` to extract result-affecting attributes from actual arguments as needed. Treat groups without a family as `opaque`. The driver wraps a single lowering in a region. Reuse the same computation function for standalone and composite calls to avoid nested regions.

- **A composite call** reuses the base building function, wrapping it once at the outermost level. Validate output indices, statistics, and consistency with the original call. See [Composite Operator Contract](../../aic-compiler-design/references/contracts.md#reusing-primitive-computations-in-composite-operators).
- **Independent calls can also participate in a group.** Validate each operator's results and import separately, as in [Indexer row operators](row-operators.md). Define the group name, matching logic and negative cases in the [fusion rules](../../aic-fusion/references/iteration.md).
- **Select Target** Follow the [CPU and CUDA dispatch](../../aic-compiler-design/references/dispatch.md) to find the actual entry point. For CPU, test base and Poly separately. When GPU schemes differ, first identify dependencies, mappings, tiling, or hardware constraints. Then decide on changes based on [optimization evidence](optimization.md#3-decide-whether-direct-is-needed).

## 5. Find the smallest change from the computation structure

| Compute structure | Reference file | When to continue modifying the backend |
|---|---|---|
| Elementwise / Broadcast | `aic/importer/unary.py`, `binary.py`, `aic/core/codegen/nvgpu/generic/elementwise.py` | Import only when scalar instructions and access patterns are available. For new layouts, check access and alignment in `broadcast.py` and `elementwise_lowering.py`. |
| Reduction / Normalization | `aic/fusion/reduce.py`, `aic/problems/reduction.py`, `aic/core/codegen/nvgpu/reduction/poly.py` | First check reduction type, initial value, and normalization writeback. New reduction state must define local accumulation, cross-partition merging, and final writeback. |
| Gather / View / Layout | `aic/importer/gather.py`, `view.py`, `aic/core/statement_lowering.py:resolve_views` | Preserve aliasing and zero-copy opportunities. Generate movement only when independent outputs, writes, or consumer layout requirements necessitate materialization. |
| Multi-output Quantization | `aic/importer/quant.py`, `aic/problems/group_quant.py`, `aic/core/codegen/nvgpu/templates/group_quant.py` | Express each group, extremes, rounding, scaling, encoding, and scale packing. Validate bit width and step size. Check against [_quantize_groups and the overall template](../../aic-compiler-design/references/codegen.md#4-trace-a-single-kernel-graph-template-with-groupquant). |
| Contraction | `aic/importer/matmul.py`, `aic/sched/matmul/`, `aic/core/codegen/nvgpu/matmul/` | Check contraction matching and candidates first. Prefer scheduling changes for tiling variations. Extend backend with new instruction mechanisms if needed. See [full architecture diagram](examples/matmul/backend.md). |
| Embedding | [gather.py](../../../../aic/importer/gather.py), [whole-graph template](../../../../aic/core/codegen/nvgpu/templates/embedding.py) | Check index types, options and indirect access first. For unsqueeze, expand and clone, verify consumers and output layouts across the entire chain. This specialization does not imply general view support. |
| RoPE / Hadamard | [rope.py](../../../../aic/importer/rope.py), [transform.py](../../../../aic/importer/transform.py) | Verify rotation range, pairing order, lookup table, and intermediate rounding. Use of `tensor.extract` requires a dedicated implementation takeover, see [row operator](row-operators.md). |
| Split TopK | [select.py](../../../../aic/importer/select.py), [SM100 generator](../../../../aic/core/codegen/nvgpu/sm100/split_topk.py) | Express stable ranking, tie order, optional normalization and the valid row count. Then verify how the implementation divides scoring, index selection and weight writes. |
| Scaling FP8 matrix multiplication | [fp8.py](../../../../aic/importer/fp8.py), [specialized fusion](../../../../aic/fusion/special/fp8.py) | Check the four inputs, transpose relationships, scale granularity, and uniqueness of the result. The framework Block GEMM has independent parameter contracts. |
| Need to shard and merge Attention | [attention.py](../../../../aic/importer/attention.py), [program entry point](../../../../aic/targets/nvgpu/attention/program.py) | Check the maximum value, exponent sum, and partial results of each shard. Validate merge order, workspace, main kernel, and merge kernel. |

## 6. Generation, reuse and binding

Select an existing implementation of the same family from [source index](../../aic-compiler-design/references/files.md). After checking [phase contract](../../aic-compiler-design/references/contracts.md#1-interfaces-between-stages), choose the modification layer based on the gap.

| Observation | Minimal Change | Validation |
|---|---|---|
| Only formula, properties, or external types differ | Importer adds real semantics, reuses existing scheduling | Homomorphic but semantically different inputs must be distinguishable |
| Unsuitable partitioning, layout, vector width or pipeline | Adjust Schedule and verify using existing Lowering | Both sides of tiling thresholds, edge tiles and resource limits |
| Add instruction mechanism, reduction state, or cross-kernel protocol | Verify handoff between [Lowering](../../aic-compiler-design/references/lowering.md) and [Codegen](../../aic-compiler-design/references/codegen.md#inspect-the-generation-path) | Fix valid and invalid plans, compare with generated artifacts, record [shared regression](../../aic-compiler-design/references/validation.md#code-generation-and-shared-regression-tests) |
| Execution time arguments or resources do not meet expectations | Trace back to [runtime guard](../../aic-compiler-design/references/runtime.md#3-arguments-and-guards) along KernelSpec or Program | Verify parameter and output order, new address, temporary space, and actual launch |

### Operator scheduling by module

Take SM100 as an example, trace from [DenseMLP and DenseMLPTP4](../../../../aic/module/mlp/dense_mlp.py) to [projection scheduling](../../../../aic/sched/nvgpu/sm100/projection/select.py) and [SiTU quantization scheduling](../../../../aic/sched/nvgpu/sm100/mlp/situ_quant.py). The following path is relative to `aic/sched/nvgpu/sm100/`.

| Decision | Code Location | Reuse and Validation Focus |
|---|---|---|
| GateUp | `mlp/gate_up.py` | Select pipeline depth by row count and whether the inputs need quantization. Test 4 and 5 rows on either side of the threshold and cover prequantized inputs. |
| SiTU and Quantization | `mlp/situ_quant.py` | Select warp partitioning, preserve BF16 rounding boundaries and quantization grouping semantics |
| Down, DownAllReduce | `mlp/down.py` | Reuse local projection tiling and Split-K. Retain TP4 release constraints. Validate communication variants do not enter local path. Physical coverage is verified by [Lowering](../../../../aic/core/codegen/nvgpu/sm100/projection/lowering.py) |
| Projections shared across modules | `projection/` | Share `ProjectionSchedule`, row count checks and dispatch by Problem. Run regression tests for MLP, HCA and MLA callers separately. |
| Specialized HCA and MLA projections | `hca/projection.py`, `mla/projection.py` | HCA owns QUp, Gate, WoB and the query budget. MLA defines projection roles and distinguishes its Gate and Output tail projections. Keep MLA tail roles separate from standalone HCA roles and preserve each accumulation order. |

Existing MLP sequentially calls GateUp, SiTU quantization, and Down or DownAllReduce. Retain the scheduling of each operator and module launch fallback. If proposing joint scheduling, clearly specify which operators jointly select intermediate layout, tiling, or budget. Validate rounding, workspace, communication, and total time against the independent approach.

## 7. Two examples of choosing the layer to change

| Decision | [RMSNorm](examples/rmsnorm.md) | [Matmul](examples/matmul/example.md) |
|---|---|---|
| Which computation decides the tiling | The row-wise squared sum is the root, first obtain the full H-axis statistic, then broadcast back to the same row | Each output tile contracts along K, M and N can be tiled independently |
| What to retain in current import | FP32 intermediate values, keepdim, weight broadcasting, and final BF16 rounding | Zero-padding, `linalg.matmul`, A/B order, and accumulation precision |
| How to determine fusion possibility | Statistics users, output visibility, read-write conflicts, and access mapping | Zero initial value, bias access direction, additional consumers, and actual epilogue capability |
| Which component can be reused | `ReductionProblem → RowPlan → emit_row` and `PolyBody` callback | `MatmulProblem → lower_schedule → backend.emit` and program binding |
| When to implement new features | First modify inline layout and parallel strategy. Extend reduction components when new states or merged semantics are needed | First modify candidates and workspace constraints. Extend physical backend when new instructions or pipeline mechanisms are introduced |
| How to validate the decision | Normalize fusion, modify per-thread tiling, compare kernel count, tail, ULP, and latency | Modify tile, compare with existing Direct and library, check actual PTX, error, and total latency |

Substitute the target operator into the same judgment. If only one scalar computation body is missing, add semantics in the Importer and regress to the shared backend. If new reduction states, cooperation scopes, or memory layouts appear, first write the parts that cannot be represented by existing components, then add the minimal implementation. Do not copy a schedule or kernel based on the operator name.
