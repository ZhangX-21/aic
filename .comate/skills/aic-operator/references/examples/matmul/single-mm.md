# From a GEMM kernel to a module with two calls

Compute `C = torch.mm(A, B)` where A is [M,K], B is [K,N], and C is [M,N]. All dimensions are 1024. Inputs and outputs are contiguous CUDA float32 tensors. TF32 multiplication is allowed with FP32 accumulation. The graph has no bias, activation, or other consumers.

**Inspect a real run first.** On sm_100a with default tiling, changing the compilation route can select different kernels for the same FX node. The example below comes from measurements. Check logs for other devices, options and versions.

| Observation point | auto match Direct | force Poly |
|---|---|---|
| FX Target | aten.mm.default | aten.mm.default |
| Scheduling | SingleCtaSchedule, BN=64, 9 levels, 3 warps per group | MmaSyncSchedule, tile=(128,64,32,2,2), 3 levels |
| Physical Plan | Tcgen05Plan | MmaSyncPlan |
| kernel symbol | aic_mm | aic_k1 |
| grid / block | (16,8,1) / (256,1,1) | (16,8,1) / (128,1,1) |
| Dynamic shared memory | 222272 bytes | 73728 bytes |
| PTX instruction fragment | tcgen05.mma.cta_group::1.kind::tf32 | mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 |
| Relative L2 error | 0.000293431 | 0.000293438 |

## 1. Reproduce from the repository root

Activate the Python environment and run `source scripts/env.sh` according to the [environment and validation steps](../../../../aic-compiler-design/references/rules.md). Run [trace_mm.py](../../../scripts/trace_mm.py) in the same clean shell. Each call launches an independent Python process. The output directory must not exist yet.

To compare generated artifacts for a fixed schedule, use [fixed-artifact comparisons](../../../../aic-compiler-design/references/rules.md#comparisons-with-fixed-artifacts) with [gemm_snapshot.py](../../../scripts/gemm_snapshot.py). The script does not launch kernels.

```bash
export AIC_TF32=1 AIC_SMEM=1 AIC_TILING_MODE=default AIC_VEC=1
unset AIC_MM_COMPARE_TORCH AIC_SCHED AIC_CUBIN AIC_CHIP AIC_SELECT AIC_TC_TILE AIC_MM_TILE AIC_TMA_MULTICAST
trace=.comate/skills/aic-operator/scripts/trace_mm.py
mkdir -p .cache
out=$(mktemp -d .cache/aic-mm-trace.XXXXXX)
python "$trace" --mode auto --dump "$out/auto"
python "$trace" --mode poly --dump "$out/poly"
grep -E 'linalg.(fill|matmul)' "$out/poly/0_input.mlir"
grep -m1 -E 'tcgen05\.mma|mma\.sync' "$out/auto/kernels.ptx" "$out/poly/kernels.ptx"
```

The script uses make_fx to extract the real ATen graph, directly calls `backend._compile`, temporarily records the compiler's lower and binding results, without modifying the repository code. It overrides the chain from FX to output, skipping Dynamo, AOTAutograd, and outer partitioning. In actual products, when entering via torch.compile, `backend._fw_compiler` will also execute passes and strategy decisions. The tracking script is for single-time default compilation diagnostics, not for performance timing or exhaustive auto-tuning.

## 2. Direct dispatch for a standalone program

The following paths are relative to aic/. N denotes core/codegen/nvgpu/. M denotes N/matmul/. S denotes sched/nvgpu/.

```text
A, B → FX: aten.mm.default
     → backend._compile → importer.driver.import_fx → read_linalg
     → targets.nvgpu.direct.compile_direct → match_standalone_matmul → contraction_problem
     → MatmulProblem → _matmul → standalone_program → matmul_schedules
     → SingleCtaSchedule → emit_program → lower_schedule
     → tcgen05.lower → Tcgen05Plan → tcgen05.emit
     → MatmulKernel → MatmulProgram → bind_program
     → GPU MLIR → PTX → bind Tensor Map → launch → C
```

| Step | Responsibility File and Function | Actual Handover Content in This Example |
|---|---|---|
| ① Check input | `backend.py:_compile`, `targets/nvgpu/direct.py:compile_direct` | Linalg has only zero-padding and contraction. Check input binding, single output, same device, FP32, static positive size, and full coverage. |
| ② Establish Problem | `core/contraction.py`, `M/contraction.py:contraction_problem` | Recover M, N using two C projections, and recover K using the reduction axis. Restore the original call argument order and verify dimensions based on A, B input bindings. Parse the target from the device, and pass precision separately if allowed. |
| ③ Select Candidates | `targets/nvgpu/matmul/dispatch.py:standalone_program` → `sched/select.py` → `S/select.py` | Construct MatmulOptions allowing independent workspaces. Default mode enters SM100 standalone search in this example. Allows workspace not equal to actual allocation. |
| ④ Choose tiles | `S/sm100/matmul/{search,candidates,policy,single_cta}.py` | The recommended function checks the device and call conditions. _direct_tf32 computes 8×16=128 output tiles, satisfying fits_medium_grid. For K≥1024 with N and K both multiples of 32, it recommends LONG_K. The standalone_candidates function sends the recommendation and alternatives to ranked_schedules. This case selects LONG_K. |
| ⑤ Build a plan | `M/compiler.py:emit_program` → `M/lowering.py:lower_schedule` → `M/tcgen05/lowering.py:lower` | With parts=1 and pad_inputs=False, dispatch by schedule type, check FP32 buffers, TMA geometry, the pipeline catalog and K bounds, then create a Tcgen05Plan retaining the full problem and candidate. |
| ⑥ Emit Data Flow | `M/tcgen05/{gemm,single_cta}.py` | Emit and re-check call conditions, select emit_single_cta_tf32_gemm. Each CTA computes 128×64. K direction has 32 blocks of depth 32, _pipeline_groups split into 10 full groups and one 2-block tail group. Producers and consumers share group boundaries. |
| ⑦ Writeback and Packaging | `N/sm100/tcgen05_gemm_ops.py`, `M/kernel.py` | Allocate TMEM, emit MMA, wait for read, publish output via shared memory, then release resources. Return MatmulKernel containing kernel text, launch parameters, and TensorMaps. MatmulProgram has only product, no padding or additional reduction. |
| ⑧ Compilation and Binding | `targets/nvgpu/matmul/runtime.py:bind_program`, `targets/nvgpu/runtime.py`, `M/tcgen05/tensor_map.py` | Assemble gpu.module, compile_to_ptx, patch by-value arguments, then load PtxModule. bind_tensor_maps creates a launcher that constructs or reuses descriptors using actual A, B, C addresses upon invocation. |
| ⑨ Call and Check | `targets/nvgpu/common/memory.py:dense_input`, `targets/nvgpu/matmul/runtime.py:run` | Input is demand-contiguous or aligned. Create C, submit kernel, internal return [C]. Script takes the first result, compares against the reference value of double matrix multiplication converted back to float. |

**Resources.** grid.x = ceil(N/64) = 16, grid.y = ceil(M/128) = 8 and grid.z = parts = 1. Each stage needs (128+64)×32×4 = 24576 bytes. The 9 stages plus 1024 bytes for alignment and (2×3+2)×8 bytes for synchronization and addressing total 222272 bytes. Here 9 is the pipeline depth and 3 counts tiles per K group.

### Shape boundaries and recommended candidates

This offline selection example uses `sched/nvgpu/sm100/matmul/policy.py:_direct_tf32` with `AIC_MM_SLICED_K=1`. The parameters are the N tile, pipeline depth, K tiles per group and partition count, in that order. The results describe this function alone. Full compilation still requires subsequent selection and lowering.

| M × N × K | Return candidates | Selection criteria |
|---|---|---|
| 1024 × 1024 × 512 | NARROW (64, 8, 2, 1) | Medium grid, short K |
| 1024 × 1024 × 1024 | LONG_K (64, 9, 3, 1) | Match medium grid, K ≥ 1024 and N, K are multiples of 32 |
| 1024 × 1024 × 1028 | NARROW (64, 8, 2, 1) | K tail block makes LONG_K inapplicable |
| 1024 × 1024 × 4096 | This function is not matched | Exceeds the K upper limit of 2048 for this single CTA branch, continue checking other candidates |
| 64 × 4096 × 2048 | DEEP_SPLIT (128, 7, 1, 4) | M narrow, split along K into four parts to increase parallelism |
| 4096 × 64 × 2048 | NARROW (64, 8, 2, 4) | N narrow, using smaller N tiling, also requires reduction |

Large M/N can further compare wide tile, persistent, and dual CTA approaches. Long K does not necessarily apply Split-K. Check output tile count, partials, spatial, reduction order, and total time first. The above thresholds apply only to this SM100 TF32 strategy.

## 3. The same operator on the Poly path

1. When importing the matmul category in `importer/__init__.py`, `@lower(torch.ops.aten.mm.default, torch.ops.aten.bmm.default, tensors=2, typed=False, op_kind="matmul", family="contraction")` registers the two overloads to ATEN. The driver selects `_mm` via OpSpec. See [Registration and Dispatch](../../../../aic-compiler-design/references/dispatch.md).
2. Both modes first traverse FX via `importer/driver.py`. `importer/matmul.py:_mm` allocates results, fills with zeros, and emits linalg.matmul. With dump enabled, check `0_input.mlir`. Both paths execute `read_linalg`. Selecting `poly` skips the entire Direct match.
3. `targets/nvgpu/program.py:GpuProgram` receives the extracted `core.linalg.Program`. Through `targets.nvgpu.poly.build_gpu_module → map_group → map_stmt`, `core/contraction.py:match_contraction` identifies the M, N, K iteration axes. The responsibility here is to recognize a single contraction.
4. `targets/nvgpu/matmul/dispatch.py:compile_contraction` reconstructs the problem via `M/contraction.py:contraction_problem`. This entry does not have independent workspace permissions and cannot apply the above Direct-specific candidates. mma_sync is selected. The two tail fields M and N each have 2 warps, resulting in 4×32=128 threads. Each warp covers 64×32 output.
5. `M/mma_sync/lowering.py` freezes warp tiling, pipeline, shared memory, and discard options. `gemm.py:emit` emits warp-level MMA. `emit_contraction` binds the output and caller arrays into a KernelSpec. This time zero_init=True, epilogue=False, and the main kernel handles zero initialization.
6. `GpuProgram` is responsible for PTX compilation, buffer planning, launch, and result return. Comparing GPU MLIR and PTX along two paths shows the same mathematical operator using different instructions. The same grid does not guarantee the kernel is the same.

## 4. Negative cases and diagnosis

```bash
AIC_SMEM=0 python "$trace" --mode direct --dump "$out/miss"
```

This command requires a Direct match while disabling the shared memory option that path needs. Expect a nonzero exit. The backend still tries GpuProgram. Use logs to distinguish compilation rejection from a different kernel running and the script reporting a path mismatch. This SM100 negative case produced GPU artifacts with relative L2 error around 5.73e-7. The script correctly rejected the result because it missed the required standalone program.

| Symptoms | Check first |
|---|---|
| Auto has no 0_input.mlir | Check the dump directory, input validation, and import errors. Direct writes the input MLIR before the match. |
| A lowered plan without an accepted plan | A physical candidate plan exists. Check for rejection at emission, argument validation or runtime binding. |
| Dispatch differs from the example | Check AIC_CHIP, AIC_TF32, AIC_VEC, manual override, target capabilities, and actual shapes. Do not fix the example's tile as a global requirement. |
| Numerical or boundary anomalies | Check computation precision, K tail groups, input stride, output initialization, and TMA descriptor. Relative L2 is the error norm divided by the reference norm. The script TF32 threshold is 1e-3, FP32 is 2e-5, applicable only for this random check against the reference. |

## 5. Composition example

In the repository root, follow Section 1 to set up the environment and run [compose_mm.py](../../../scripts/compose_mm.py).

```bash
python .comate/skills/aic-operator/scripts/compose_mm.py
```

This section demonstrates binding and reuse of the selected backend. The script directly constructs MatmulProblem, skipping FX and Linalg. Newly added self-generated operators should be integrated into the Importer following the [complete example](example.md). TwoMatmuls is an inference example in the script. All three inputs are contiguous 1024×1024 FP32 matrices on the same CUDA device, 16-byte aligned, allowing TF32. The two steps have consistent shapes and precision, and standalone_program and bind_program are called only once during construction. If padding, partitioning, reduction, or workspace occurs, the script stops to avoid miscounting multi-stage programs as a single kernel.

```text
X  ──┐
     ├─ aic_mm(X, W1) ── H ──┐
W1 ──┘                       ├─ aic_mm(H, W2) ── Y
                         W2 ──┘
```

1. **Pre-check** Forward checks X, W1, and W2. If W2 is a transpose view, directly return PyTorch's (X @ W1) @ W2. Select the entire path only before the first step.
2. **Execution** The first call returns [H]. The second read H and W2, returning [Y]. H is 4 MiB, retained until the second submission. Both uses are in the same CUDA stream. The launcher updates pointers. TensorMaps bind by address. Events and buffer lifetimes are managed separately across streams.
3. **Verify** the script runs one independent test, one combined test, and one fallback test. After each synchronization, compare relative L2 against FP64 reference values, with threshold 1e-3 only for this example. Counts come from AIC Launcher.__call__, excluding PyTorch's own GPU work.

Combined calls should record two `aic_mm` invocations, single calls once, and zero fallback cases. Verify the numerical results and call counts separately. If the shape, layout, precision, or device changes in the second step, reselect and bind the corresponding implementation.
