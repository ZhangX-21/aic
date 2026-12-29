# Matmul implementation and tuning

Corresponds to the compute-intensive case in the [single operator eight-step flow](../../../SKILL.md). Use the same `torch.mm` to compare in-graph contraction, standalone program, and library. First review the [Matmul overall architecture diagram](backend.md), then use the [single compilation trace](single-mm.md) to inspect the specific plan.

## 1. Fix the call and precision

This example is an independent `C = torch.mm(A, B)` where A is `[M,K]`, B is `[K,N]`, and C is `[M,N]`. All three are contiguous FP32 tensors with no bias, transpose, batch, or in-place update. The caller allows TF32 multiplication and FP32 accumulation, writing the result to a new output. Precision tolerance, shape, layout, and workspace permissions are candidate inputs.

- Example with `M=N=K=1024`. Let m and n correspond to output coordinates, `C[m,n] = Σ_k A[m,k] × B[k,n]`. Split M and N to generate independent tasks. Splitting K requires merging partial sums.
- In scenarios where TF32 is not allowed, disable the corresponding license and use the respective reference, error threshold, and backend. Re-evaluate data movement and support conditions for small M projection, transpose view, BMM, and quantized GEMM.

## 2. Establish two baselines

Pass dimensions in the order `M,N,K` with random seed 13. Numerical reference is `torch.mm(A.double(), B.double()).float()`. For this example with random inputs, each implementation must satisfy `‖out-ref‖₂ / ‖ref‖₂ < 1e-3`. When changing tile sizes while keeping the accumulation order unchanged, compare the candidate result with the original result element-wise. Zero-reference cases require separate absolute error checks.

The performance baseline uses the same input with `torch.mm`, and both sides allow TF32. Multiply-add counts 2 FLOP. The TF32 computation path still counts 4 bytes per element for FP32 input and output. A and B are read once each, and C is written once. If reading old C, bias, or scale is required, add them according to the contract.

| Quantity | Derivation | 1024³ |
|---|---|---|
| F | `2MNK` | 2,147,483,648 FLOP |
| Q_min | `4(MK+KN) + 4MN` B | Read 8 MiB, write 4 MiB |
| Algorithm Compute Intensity | `2MNK / [4(MK+KN+MN)]` | 170.67 FLOP/B |

### Estimate peak performance by instruction path

Demonstrate the [Roofline computation](../../../../aic-kernel-optimize/references/performance-model.md) with hypothetical parameters. Assume a cold cache bandwidth of 8 TB/s and reference throughputs of 850 and 210 TFLOP/s for the two instruction paths. Actual validation must replace the reference data with the target device's equivalent precision.

| TF32 path | Reference TFLOP/s | Balance FLOP/B | Compute µs | Memory access µs | Ideal µs |
|---|---:|---:|---:|---:|---:|
| Direct, `tcgen05.mma` | 850 | 106.25 | 2.526 | 1.573 | 2.526 |
| Poly, `mma.sync` | 210 | 26.25 | 10.226 | 1.573 | 10.226 |

Both paths prioritize checking the computation side first. The model assumes ideal data reuse, but actual cross-CTA re-reads may increase memory access cost. This example has 128 CTA. Parallelism and pipeline fill time still need to be checked on the 152 SMs of the reference device.

### Vary M with N and K fixed at 4096

The table is derived only from formulas and has not run these shapes. As M decreases, each read of B serves fewer output rows. The balance points of the two instructions differ, and the same shape may require different optimization orders.

| M | Strength FLOP/B | Check against the reference value first as above |
|---:|---:|---|
| 1 | 0.50 | Weight loading, launch latency, and parallelism |
| 6 | 2.99 | Decode small batch weight reuse |
| 32 | 15.75 | Both paths first check bandwidth |
| 128 | 60.24 | Direct first checks bandwidth, Poly first checks computation |
| 512 | 204.80 | Both paths first check computation |
| 1024 | 341.33 | Instruction throughput and pipelining |
| 4096 | 682.67 | Instruction throughput, tiling reuse, and tail wave |

## 3. Preserve full contraction semantics

[importer/matmul.py](../../../../../../aic/importer/matmul.py) already registers `@lower(torch.ops.aten.mm.default, torch.ops.aten.bmm.default, tensors=2, typed=False, op_kind="matmul", family="contraction")`. `_mm` constructs the output, fills it with zeros and emits a named op. The following excerpt from `0_input.mlir` for a two-dimensional mm omits buffer conversions.

```mlir
%init = tensor.empty() : tensor<1024x1024xf32>
%zero = arith.constant 0.0 : f32
%seed = linalg.fill ins(%zero : f32) outs(%init : tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
%c = linalg.matmul ins(%a, %b : tensor<1024x1024xf32>, tensor<1024x1024xf32>)
                   outs(%seed : tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
```

After generalization, the iterator is `[parallel, parallel, reduction]`. `aic/core/contraction.py:match_contraction` checks data dependencies between two inputs, reads the old accumulated value, and performs scalar multiply-add with yield.

| Iteration point `(m,n,k)` | Index mapping | Impact on tiling |
|---|---|---|
| A | `(m,k)` | A subblock is reusable across multiple columns for the same output tile |
| B | `(k,n)` | A B subtile can be reused across multiple rows |
| C | `(m,n)` | The same output coordinate must merge all K tiles, initial value applied once |

## 4. Verify fusion and dispatch

**Poly entry point.** `read_linalg` generalizes the Named Op and calls `core.linalg.extract`. `GpuProgram` directly consumes the extracted statement. `targets.nvgpu.poly.map_stmt` checks the parallel legality of m and n and enters `targets/nvgpu/matmul/dispatch.py:compile_contraction`. `contraction_problem` recovers M/N/K and types from the matching result. Zero filling in `fusion/nvgpu.py` can only be removed when physically absorbed by the plan. This example has `zero_init=True` and `epilogue=False`. Adding bias or activation requires re-validating users, additional operand access mappings, and write-back order.

**Direct Entry.** `match_standalone_matmul` checks for zero initial value, contraction, optional column bias and ReLU, and full output and parameter positions in the same Linalg statement. `contraction_problem` is built from access mapping and types. Runtime inputs are used to validate shapes, layouts, and binding addresses. Standalone programs allow their own workspace, with matching conditions as described in [dispatch tracing](single-mm.md). `--mode direct` in this example requires the profiler to only see `aic_mm`. [dispatch regression test](../../../../../../tests/codegen/test_linalg_entry.py) fixes FX, only changing the Linalg initial value from zero to one, confirming Direct rejects and the graph path correctly retains the initial value.

**Extended validation.** First validate Poly's layout, candidates, specialized schedules, and backend capabilities. New Direct specializations identify constrained scenarios on the same Linalg and reuse downstream interfaces. If only one valid fast candidate is missing, prioritize adding it. For algorithms that require workspace, cross-kernel merging, or additional synchronization, clearly define who allocates, when it is released, and how to fallback on failure.

## 5. Derive the plan and code generation components from the root

Paths are rooted at `aic/`, with the following backend files in `core/codegen/nvgpu/matmul/`. Selection is handled in `sched/nvgpu/select.py` and `sched/nvgpu/sm100/`.

1. **General tiling.** For a `BM × BN` output tile of C, read a `BM × BK` tile of A and a `BK × BN` tile of B per step for `ceil(K/BK)` iterations along K. Establish output ownership first. Check edge tiles, shared storage, the pipeline and accumulation precision. The target backend selects instructions and thread organization.
2. **This is Poly.** `MmaSyncSchedule` has a tile of `(128,64,32,2,2)`, with the first 3 numbers representing BM/BN/BK, and the last 2 numbers being the warp counts in each direction. There are 128 CTA, each with 4 warps and 128 threads, K loop has 32 blocks. The original data volume in the 3-level cache is `(128+64)×32×4×3 = 73728` bytes, consistent with the dynamic shared memory in this case.
3. **Standalone program in this example.** `SingleCtaSchedule` uses a 128×64 output tile, a 9-stage pipeline and 3 K tiles per group. The grid is again `(16,8,1)` with 256 threads and 222272 bytes of dynamic shared memory per block. With `parts=1`, there is no padding, workspace or additional reduction. See the [single-call trace](single-mm.md) for the resource calculation.
4. **Reuse backend.** Both paths use `lowering.py:lower_schedule` to select `simt`, `mma_sync`, or `tcgen05` based on schedule type. The `lower` backend validates geometry and constraints. `emit` generates memory accesses, synchronization, multiply-add, and writeback. Inside the graph, `emit_contraction` binds `KernelSpec`. Independent entry uses `emit_program → MatmulProgram → bind_program`. Emitter is not copied when only tiling is added.
5. **Validate resource boundaries.** K-splitting, persistence, or input padding may change the number of launches and workspace. Account for additional overhead as described in [Split-K](split-k.md), ensuring bias, activation, and final rounding are executed exactly once after full reduction.

## 6. Reproduce and inspect the execution path

Configure the environment according to the [validation protocol](../../validation.md) using a fresh process. The last command is only for devices and shapes that have the corresponding backend and can match the single-kernel Direct path. These results were obtained on SM100.

```bash
case_py=.comate/skills/aic-operator/scripts/operator_cases.py
mkdir -p .cache
out=$(mktemp -d .cache/mm.XXXXXX)
unset AIC_TC_TILE AIC_TC_STAGES AIC_TC_MS AIC_SCHED AIC_SELECT AIC_CUBIN
python "$case_py" matmul --show-ir
python "$case_py" matmul --cuda --dump "$out/poly" --bench 3
AIC_TC_TILE=64,64,32,2,2 AIC_TC_STAGES=3 AIC_TC_MS=1 python "$case_py" matmul --cuda --dump "$out/tile64" --bench 3
python "$case_py" matmul --cuda --shape 300 516 76 --dump "$out/tail"
python "$case_py" matmul --cuda --mode direct --dump "$out/direct" --bench 3
```

`AIC_TC_TILE` affects the default selector. Set `AIC_TC_STAGES` and `AIC_TC_MS` explicitly. Check the actual grid and shared memory. Use [trace_mm.py](../../../scripts/trace_mm.py) to inspect the schedule type, physical plan, absorbed initial value and workspace. See [negative cases](single-mm.md) for the `AIC_SMEM=0` Direct miss test. Keep separate directories for different shapes.

## 7. Assess gains and decide what to try next

In fixed K tiling and pipeline depth, adjust Poly's BM from 128 to 64. Check if CTA count doubles and if dynamic shared memory decreases from 73728 to 49152 bytes. Compare cold and warmup latency, variance, and relative error separately. When comparing against Direct, changes in instructions, thread assignment, and pipeline also occur, so not all differences can be attributed to BM.

## 8. Regression tests and delivery

```bash
python -m pytest -q -rs tests/codegen/test_linalg_entry.py tests/codegen/test_operator_regions.py
python tests/test_sched.py
```

Test non-zero initial values, extra consumers, tail blocks, transposes, padding, and partitioned reductions. Record the actual launch, workspace, precision, timing, and support scope for each path according to [report template](../../validation.md).
