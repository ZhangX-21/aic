# Three-way comparison for Matmul, Bias and ReLU

The [fusion example](../../../aic-fusion/references/examples/contraction.md) covers P1 legality and external users. Here we estimate writeback and execution cost. For FP32 with `M=256, N=256, K=4096`, the product and bias result each occupy 256 KiB. Removing both writes and both reads saves 1 MiB of requested traffic. A P-way Split-K needs `P×256 KiB` of partial sums plus readback. Exclude reduction costs common to both implementations when computing the difference.

## Reproduce from the repository root

First prepare the environment according to [engineering checks](../../../aic-compiler-design/references/rules.md). Use the [comparison script](../../scripts/compare_gemm.py) to measure PyTorch expressions, AIC full graph, AIC standalone matrix multiply followed by PyTorch Add and ReLU. The script directly compiles FX. Explicitly split comparisons allow the main loop to change. All differences cannot be attributed to fusion.

```bash
tools=.comate/skills/aic-kernel-optimize/scripts
out=$(mktemp -d)
unset AIC_SCHED AIC_CUBIN AIC_MM_TILE AIC_MM_OPT AIC_SELECT
export AIC_COMPILE_MODE=auto AIC_FUSE=1 AIC_MLIR_PRE=0 AIC_EPILOGUE=1
export AIC_MM_COMPARE_TORCH=0 AIC_MM_SLICED_K=1
AIC_TF32=1 AIC_SMEM=1 AIC_TILING_MODE=default AIC_VEC=1     python "$tools/compare_gemm.py" epilogue --dump "$out/fused"
python "$tools/inspect_ptx.py" "$out/fused/kernels.ptx" --out "$out/fused-asm"
python "$tools/inspect_ptx.py" "$out/fused/standalone/kernels.ptx" --out "$out/mm-asm"
```

Follow the [Direct entry point](../../../../../aic/targets/nvgpu/matmul/direct.py) and [scheduling strategy](../../../../../aic/sched/nvgpu/sm100/matmul/policy.py) to confirm conditions. The current `direct_epilogue` only handles the above M, N, K. When the default tiling condition holds, TF32 selects an 8-way sum with 2 MiB of memory. When TF32 is disabled, this Direct epilogue path selects a 32-way sum with 8 MiB of memory. After reshaping, P1 may still match, so check Poly against the actual execution separately.

- The script uses bounded integers for zero-tolerance checks and verifies that CUDA events include at least one generated symbol. Inspect the full launch sequence and SASS for each stage separately. One matching symbol cannot rule out fallback or auxiliary kernels. The script reports stream times after alternating warmup rounds. These times may include host submission gaps. Measure real input distributions, cache effects and the original model baseline separately.
- In one CC 10.0 run the whole graph executed `aic_mm` and `aic_reduce_k`. The split version also ran separate Add and ReLU kernels. Offline assembly reported 106 registers for each main kernel and 17 and 15 for the respective reduction kernels. Check actual results for other devices and tilings.
- Compare the path, input precision, tiling count, workspace, and grid. Use positive and negative parts along with cancellation in the input to confirm that Bias and ReLU are executed only once after the full summation. Additional input for the product should retain this output. Narrow the fusion scope if necessary. Return to [fusion validation](../../../aic-fusion/references/validation.md).
