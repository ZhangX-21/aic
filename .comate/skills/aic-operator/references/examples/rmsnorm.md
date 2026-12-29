# RMSNorm implementation and tuning

From the [Single Operator Eight-Step Flow](../../SKILL.md), examine an operator composed of multiple basic computations. The goal is to read one row at a time, compute statistics, and use them to perform normalization and weighted rewrite. First, validate that existing Poly row reduction can handle these tasks. The current implementation does not require adding a dedicated RMSNorm kernel.

## 1. Fix the call and observable results

This example uses `torch.nn.functional.rms_norm`. Inputs `x[M,H]` and weights `w[H]` are contiguous BF16. Normalization is along the last dimension. `eps=1e-6`. The caller only takes `y[M,H]`. There is no residual update, aliasing, or external state.

```python
def forward(x, w):
    return torch.nn.functional.rms_norm(x, (x.shape[-1],), w, 1e-6)
```

```text
u[m,h] = fp32(x[m,h])
s[m,0] = Σ_h u[m,h] * u[m,h]
r[m,0] = rsqrt(s[m,0] / H + eps)
y[m,h] = bf16((u[m,h] * r[m,0]) * fp32(w[h]))
```

All intermediate computations use FP32. Round once after multiplying with weights. If the target operator first converts to BF16 before multiplying with weights, returns rstd, or performs in-place residual accumulation, rewrite the contract and reference. Recheck visible outputs and fusion conditions.

## 2. Establish reference results and performance baselines

- [Validation script](../../scripts/operator_cases.py) `check_values` computes using double and converts to BF16 via FP32. Model performance baseline uses the same input set for `F.rms_norm`. SGLang custom RMSNorm requires separate testing of the actual called library.
- Allow variation in the order of floating-point reductions. For example, the maximum error against PyTorch is no more than 1 BF16 ULP, while reporting discrepancies against a high-precision reference. Align devices, strides, shapes, dtypes, and data. Use seed M+H to generate `2 * randn` inputs and `1 + 0.1 * randn` weights sequentially, then convert to BF16.

### Estimate computation and traffic per row

Count according to [performance analysis method](../../../aic-kernel-optimize/references/performance-model.md). Each line has H squared operations, H−1 summations, one division, one addition of eps, 2H normalizations, and weighted multiplications. Count division as one floating-point operation. List separately one rsqrt per row. Ignore type conversions. When only outputting y, count the weight as reading once for the entire problem.

| Quantity | Derivation | M=1024, H=4096 |
|---|---|---|
| F | `M(4H+1)` | 16,778,240 FLOP, plus 1,024 rsqrt |
| Minimum read | `2MH + 2H` B | x 8 MiB, w 8 KiB |
| Minimum writes | `2MH` B | y 8 MiB |
| Q_min | `4MH + 2H` B | 16,785,408 B |
| Algorithm Compute Intensity | `F / Q_min` | Approximately 1.00 FLOP/B |

Prioritize validation of read/write and reduction synchronization. Use hypothetical parameters to demonstrate cold cache estimation. Assuming all required bytes go through HBM, the memory access lower bound is 2.098 µs at 8 TB/s. Optimistically estimate based on FP32 multiply-add throughput of 53 TFLOP/s, giving a base arithmetic time of 0.317 µs. Take the larger of the two values, resulting in an ideal time of approximately 2.098 µs, not yet accounting for rsqrt, instruction dependencies, and synchronization. Hot cache requires separate traffic and reference bandwidth from the corresponding level.

## 3. Inspect the Linalg IR from the importer

CUDA's `F.rms_norm` retains `torch.ops.aten._fused_rms_norm.default` and uses `getitem` to take the first result from `fx/*_full.txt`. `aic/importer/norm.py:_rms_norm` registers both the overload and `torch.ops.aten.rms_norm.default`. The upstream expanded formula continues to use the base operator import.

First read `_rms_args`. It parses positional and keyword arguments, requiring static positive integer suffixes that match the input trailing axes. Optional weight shapes must equal the full suffix, with type matching the input type or FP32. CUDA's `_fused_rms_norm` further requires weights to match the input type. eps defaults to FP32 machine precision. Explicit values must be finite and within FP32 range. This import entry accepts FP32, BF16, and FP16. CPU compilation has additional input and output type restrictions.

Re-read [actual computation](../../../../../aic/importer/norm.py) and [public interface](../implementation.md#combine-elementwise-operations-and-reductions). `_rms_norm` extracts parameters via `_rms_args` and calls the shared function `rms_norm`. Fusion overload assembles `tensor_tuple(y, rstd)`, while ordinary overload returns only y. Here are the computation functions within the category file.

```python
def rms_norm(em, x, dims, weight, eps):
    if not finite_fp32(eps):
        raise UnsupportedOp("rms_norm requires a finite FP32 epsilon")
    dtype = em.dtype_of(x[0])

    def inverse_rms(b, mean):
        shifted = arith.addf(b, mean, arith.const(b, float_literal(eps)))
        return math.rsqrt(b, shifted)

    def normalize(b, v, scale, w):
        y = arith.mulf(b, v, scale)
        return y if w is None else arith.mulf(b, y, w)

    square = pointwise(em, arith.mulf, x, x)
    rstd = reduce_mean(em, square, dims, keepdim=True, then=inverse_rms)
    y = pointwise(em, normalize, x, rstd, weight, dtype=dtype)
    return y, rstd
```

`pointwise(em, arith.mulf, x, x)` denotes squaring. The same SSA is read once, and half-precision input is promoted once. Both square and root mean square output FP32, with only y specifying the original dtype. Use `then` to group division, adding eps, and rsqrt in the same region. The final `normalize` performs an extra multiplication when weights are present. When no weights are present, the callback receives `None`, and there is no corresponding input in IR. Expected four generics and one fill. The importer has no thread count, tiling, or launch logic.

| Compute | Iteration and Access | Check in `0_input.mlir` |
|---|---|---|
| Square Sum | Read `(m,h)`, write `(m,0)`, iterator is parallel, reduction | `arith.extf` promoted to FP32, `arith.mulf` for square. `linalg.fill` initialized to zero, `arith.addf` accumulated in `linalg.generic` |
| Root mean square | One FP32 scalar per row | `arith.divf` divided by H, then add eps, finally `math.rsqrt`. Use FP32 machine epsilon if eps is unspecified |
| Normalization and Writeback | `x(m,h)`, `r(m,0)`, optional `w(h)` write `y(m,h)` | Multiplication remains FP32, final `arith.truncf` writes BF16 |

When the second result of `_fused_rms_norm` is also read, rstd must be retained. Compare the `(y, rstd)` inside the Region with the function return `(rstd, relu(y), y)` as in [test_rms_result_order_and_additional_user](../../../../../tests/codegen/test_compute_regions.py). When a new operator reuses this process, first verify the suffix axis, divisor, weight shape, and rounding position.

## 4. Determine fusion scope from the root operation

```text
x → promote, square → SUM(h) → divide by H, add eps, rsqrt ─┐
└──→ promote ────────────────────────────────────────────────┼→ multiply twice → BF16 y
w[h] ────────────────────────────────────────────────────────┘
```

Root at `SUM(h)`. Output all H squared terms in one line, along with the row statistic and weight vector. No dependencies across different m. After `core.linalg.extract`, check `aic/core/statement_lowering.py:fuse_elementwise` for handling scalar chains. Then check `fusion/reduce.py:match_rowreduce` and `fusion/nvgpu.py:match_group`.

- `_reduce_epilogue_for` identifies epilogue of statistics. `_rownorm_for` requires intermediate statistics to be eliminable, read only by a single subsequent use, writeback domain matches reduction domain, last axis access is available, and movement of computation does not cause read-write conflicts.
- `targets.nvgpu.poly.map_group` first attempts full normalization, falling back to smaller reduction on failure. `build_gpu_module` removes absorbed statements based on the actual returned `folds_init`, `epilogue`, and `norm`. If rstd is also to be returned, retain visible writebacks and re-validate.
- Debugging with `AIC_ROWNORM=0` disables only the final normalization fusion. Check the remaining statistics computation and element-wise output to avoid treating it as a baseline with all fusions disabled.

## 5. Derive the schedule and reuse Codegen

In `aic/core/codegen/nvgpu/reduction/` sequentially check `poly.py:compile_reduction → compiler.py:plan_reduction → lowering.py:lower_reduction → compiler.py:emit_kernel → row.py:emit_row`.

1. Construct a `ReductionProblem(shape=(M,H), axis=1, operation=SUM, normalize=True)` from the root statement. Input is BF16, reduction result and accumulator are FP32. Final BF16 is normalized backwrite. Cross-CTA independent atomic adds cannot be directly used by the current CTA to complete normalization. This plan does not split rows.
2. `generic/broadcast.py:vector_width` computes the common valid vector width for input and output accesses on the last dimension. It checks continuity, offset, row stride, alignment, and divisibility. Contiguous BF16 with H=4096 results in width=8, leading to 512 vector blocks per row.
3. `aic/sched/nvgpu/common/reduction.py` defaults to two vector blocks per thread, resulting in 256 threads. `RowPlan` uses one CTA per row, 8 warps, and 2 rounds of uniform coverage. Thread t's u-th round starts at `(t + u × 256) × 8`. Two rounds are unrolled to retain values needed later. When uniform coverage is not possible, a boundary-aware loop is used and required inputs are re-read.
4. `PolyBody.load/fold` handles indexing and local computation. `common/reduction.py:block_reduce` merges within a warp. For multiple warps, each writes an FP32 sum. These sums are merged and broadcasted via shared memory and synchronization. Temporary storage is statically allocated. Dynamic shared memory for logging is zero.
5. Normal row sum writes statistics via `write`. Normalization reuses the same `emit_row`, using `norm_inputs` to retain or load inputs, `finish` for epilogue statistics, and `normalize` calls `normalize_lanes` to write back. `bindings` removes internal arrays. `KernelSpec` is passed to `GpuProgram` to generate PTX and launch.

Reuse the [ReductionBody and NormalizationBody](../../../../../aic/core/codegen/nvgpu/reduction/kernel.py) kernel interface. For example, change to `x * rsqrt(sum(x*x) + eps)`, retain the same SUM and row mapping, and remove the division by H and weight access. First verify the existing callback handling changes. If joint maintenance of mean, variance, and count states is needed, define local states, merge order, initial values, and synchronization first, then extend the plan and emitter.

**How to validate reuse.** [test_reduction_plan.py](../../../../../tests/codegen/test_reduction_plan.py) uses `test_normalization_tail` to check expansion selection for 1024 and 1025 with a weightless FP32 normalization. `test_emit_without_poly_statement` injects a Sum class that implements `load / fold / write` into the same `emit_kernel`, verifying the generated shuffle and writeback. The latter is a unit test for the emitter, but formal integration still requires the Importer.

```bash
python -m pytest -q tests/codegen/test_reduction_plan.py -k 'normalization_tail or emit_without_poly_statement'
```

## 6. Run and check boundary cases

At the repository root, complete [environment setup](../validation.md) and select an idle device. The script defaults to offline checking the import of `_fused_rms_norm`. The above framework call is executed with `--cuda`.

```bash
case_py=.comate/skills/aic-operator/scripts/operator_cases.py
mkdir -p .cache
out=$(mktemp -d .cache/rmsnorm.XXXXXX)
unset AIC_ROW_CHUNKS AIC_ROWNORM
python "$case_py" rmsnorm --show-ir
python "$case_py" rmsnorm --cuda --dump "$out/default" --bench 3
AIC_ROWNORM=0 python "$case_py" rmsnorm --cuda --dump "$out/separate" --bench 3
AIC_ROW_CHUNKS=4 python "$case_py" rmsnorm --cuda --dump "$out/chunks4" --bench 3
python "$case_py" rmsnorm --cuda --shape 7 128 --dump "$out/warp"
python "$case_py" rmsnorm --cuda --shape 7 1025 --dump "$out/tail"
```

Verify the single warp path for `[7,128]` and the scalar tail for `[7,1025]`. Check thread count, unrolling, barriers, actual launch count, and maximum ULP. Ensure normalization can be fused even when row width is not divisible by vector length.

## 7. Choose an implementation from the evidence

Compare the default configuration, `AIC_ROWNORM=0` and `AIC_ROW_CHUNKS=4` separately. The first override tests materialization of statistics. The second changes per-thread work. Inspect the compiled plan and actual launches, then use `16,785,408 / (elapsed µs × 10⁶)` to compute effective TB/s for the default shape. Account for temporary traffic between kernels and cache hits.

## 8. Regression tests and delivery

Run `python -m pytest -q tests/codegen/test_linalg_entry.py tests/codegen/test_reduction_plan.py tests/codegen/test_importer_precision.py`. Re-test cases with no weights, different suffixes, zero rows, extreme values, additional rstd users, and non-contiguous inputs. Document functionality, actual match, and gain scope per [validation report](../validation.md).
