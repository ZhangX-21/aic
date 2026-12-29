# FP8 GEMM dispatch, resources and measurements

## Current compilation path

Trace from [FP8 binding](../../../../../aic/targets/nvgpu/sm100/tc100.py) to [candidate scheduling](../../../../../aic/sched/nvgpu/sm100/matmul/fp8.py), [prediction sorting](../../../../../aic/sched/nvgpu/sm100/matmul/fp8_cost.py), [physical validation](../../../../../aic/core/codegen/nvgpu/matmul/tcgen05/fp8_lowering.py), and [storage](../../../../../aic/core/codegen/nvgpu/matmul/tcgen05/storage.py). Compute `A[M,K] × B[N,K]ᵀ`. Separate tensor, row, and block mappings. Verify the direction, encoding, stride, and packing of the scaling factors.

| Scheduling group | Current mechanism | Priority validation |
|---|---|---|
| 0 | [Warp MMA](../../../../../aic/core/codegen/nvgpu/matmul/mma_sync/fp8.py), register accumulation | small shape fixed cost, fragment loading, K expansion, and wide load limitations |
| 1 | Single CTA, `cp.async` moves data into shared memory, TMEM accumulation | BN, pipeline depth, actual Tile and grid coverage |
| 2 | Persistent CTA pairs, TMA transfers, support block scaling | Tasks and logging, tail waves, CTA waiting, accumulation and scale slots, writeback |

## Check the predictions

Follow the [engineering environment](../../../aic-compiler-design/references/rules.md) setup, run the [offline script](../../scripts/fp8_plan.py) from the repository root. It shows ISL model candidates and the current selected plan, calls resource validation, and does not launch GPU. `model_bytes` is a traffic item in the prediction model, not necessarily covering packing, scale, and all intermediate reads and writes.

```bash
tools=.comate/skills/aic-kernel-optimize/scripts
unset AIC_FP8_SCHED AIC_SELECT
export AIC_TILING_MODE=default
python "$tools/fp8_plan.py" 128 128 128
python "$tools/fp8_plan.py" 512 512 512
python "$tools/fp8_plan.py" 4096 4128 4096 --scales row
python "$tools/fp8_plan.py" 4096 4096 4096 --scales block
```

One check with the defaults selected groups 0, 1, 2 and 2 in order. Replace the last case with `256 128 384 --scales block` and expect rejection with exit code 2. The block path currently requires M, N and K to be multiples of 256, 128 and 512 respectively, so `M%256=N%128=K%512=0`. Check the other modes against their [tile rules](../../../../../aic/core/codegen/nvgpu/matmul/common/fp8.py).

As a rejection shape example, the multiply-add operation requires about 25,165,824 FLOP with minimal read/write of `(256+128)×384 + 256×128×2 + (256+1)×3 = 213,763 B`, including one ratio byte per 128 K elements. The intensity is approximately 117.73 FLOP/B. The formula can be written but is not guaranteed to be executable by the backend. [Block ratio packing](../../../../../aic/targets/nvgpu/sm100/tc100_tma.py) requires four K groups to form a byte. This shape has only three groups, so it cannot directly use the predicted values from four groups. Adjacent K=512 can serve as a positive example.

## Verify on hardware

The [comparison script](../../scripts/compare_gemm.py) uses the same bounded integer inputs and power-of-two scales. In tensor and row modes it compares `torch._scaled_mm` with the AIC FX compilation path. In block mode, a separate test process uses [test registration](../../../../../tests/ops/framework/fp8.py) and explicit dequantization for reference checks and times only AIC. Test registration does not establish that the production framework binds the same call.

```bash
tools=.comate/skills/aic-kernel-optimize/scripts
out=$(mktemp -d)
unset AIC_FP8_SCHED AIC_SELECT
export AIC_TILING_MODE=default AIC_FUSE=1 AIC_MLIR_PRE=0 AIC_COMPILE_MODE=auto
for mode in tensor row block; do
    python "$tools/compare_gemm.py" fp8 --scales "$mode" --shape 512 512 512 --dump "$out/$mode"
done
python "$tools/inspect_ptx.py" "$out/block/fp8_gemm.ptx" --out "$out/asm"
python -m pytest -q -rs tests/codegen/test_fp8_import.py -k 'test_fp8_program and block or test_block_scale_offset_reuse'
```

Compare `fp8_gemm.select.txt`, `fp8_gemm.sched.mlir`, PTX, and events. The original scale is in block mode as UE8M0 bytes, with A as `[M,K/128]` and B as `[N/128,K/128]`, packed into 32-bit words according to the [runtime contract](../../../../../aic/targets/nvgpu/sm100/fp8_runtime.py). Actual deployment requires validation of accuracy and benefits using real data distributions, non-integer tiles, and the original model implementation, following [import test](../../../../../tests/codegen/test_fp8_import.py) and [quantization strategy](../strategies/quantization.md).

## Using historical experiments

- In an earlier B200 comparison of ordinary FP8 at 4096³, changing the CTA pair pipeline from six stages to four increased throughput from about 2871 to 2987 TFLOP/s. At `128³`, conventional warp MMA took about 1.54 µs and single-CTA tcgen05 about 2.15 µs. Match shapes, inputs and measurement methods before repeating the comparison.
- First compare [supply](../architectures/sm100/tma.md) and [tail wave](../architectures/sm100/cluster.md), then locate [pipeline waiting](../architectures/sm100/pipeline.md). When scaling granularity, quantization preparation, and output precision differ across libraries, split the results.
- The efficiency, fixed overhead, and per-wave cost of the cost model are fitted using the same batch of data. Coefficients must be interpreted jointly. Use the held-out shapes to measure the sorting error, especially verifying partial N blocks and small matrices. Do not treat the training set hit rate as independent validation.
