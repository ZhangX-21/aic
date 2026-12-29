# Quantized MLP execution and fallback

## Trace one FX node to three kernels

Take MXFP8 Decode as an example. To evaluate priority based on the timeline, see [MLP Analysis at the Model Layer](../../../aic-model-optimize/references/examples/mlp.md).

1. Find `sglang.module_mlp.default(x, dep, module_id)` in the host graph. Check the [binding switch](../../../../../aic/integration/sglang/bindings.py) `AIC_MLP_MODULE=1` and [decode_mlp](../../../../../aic/module/mlp/mlp.py). Register the layer lookup with `set_mlp_module_resolver` before warming up. At each entry, parse the current layer and check both projection plans, bias-free status, reduction mode, and `SituAndMul` parameters. If eligibility fails, call the original node once.
2. Check [DenseMLP.supports](../../../../../aic/module/mlp/dense_mlp.py) and [line limit](../../../../../aic/sched/nvgpu/sm100/projection/schedule.py). The current entry requires compute capability 10.0, BF16 input [M,4096] with M in 1–8. Two groups of E4M3FN weights are [7168,4096], [4096,3584], and uint8 scale [7168,128], [4096,112]. All tensors are on the current CUDA device, contiguous, and aligned to 16 bytes.
3. Single GPU executes sequentially [GateUp](../../../../../aic/module/mlp/projection.py) → [SituQuant](../../../../../aic/module/mlp/situ_quant.py) → Down. The intermediate BF16 [M,7168] is activated and quantized into FP8 [M,3584] and uint8 [M,112]. When eliminating writeback, verify the two output paths, activation precision, and the input order of Down. Caches are reused by device, row count, and activation math options. Stale weights cannot be cached.
4. TP4 uses `DenseMLPTP4` and `DownAllReduce`. Reject when `dep` is non-empty. Install `set_mlp_tp4_resolver` before capturing. Verify pre-built plan, current stream, workspace, and communication group. All participants vote at GateUp before passing group. If group is not passed, caller ensures eligibility and order consistency. Confirm downstream does not repeat reduction.

In a [configured build environment](../../../../../README.md#build-from-source), run the [focused tests](../../../../../tests/codegen/test_dense_mlp.py).

```bash
source scripts/env.sh
python -m pytest -q -rs tests/codegen/test_dense_mlp.py tests/codegen/test_situ_fusion.py
```

`test_single_device` checks the order, weight refresh, and miss handling of `gate_up_mxfp8`, `situ_mxfp8`, and `down_mxfp8` on supported GPUs using a simulated framework object. `test_tp4_preflight` only verifies the preparation and rejection logic. Real model load, communication, and end-to-end performance must be tested separately.

## Compare against the original call

- **Single GPU.** If the plan cache is cold during stream capture, keep the original call. Change the weights for the same ID, reuse warmed-up geometry and verify that the new weights are read. Test empty batches, unsupported row counts, input layouts, activation parameters and bias. If preparation fails at any stage, check how often the original call runs. See [projections and SiTU](../../../aic-operator/references/implementation.md#operator-scheduling-by-module) for scheduling.
- **TP4** `set_mlp_tp4_resolver(resolver, group=group)` is installed by four participants before capture. It is disabled when voting resources are unavailable. The plan must use the corresponding communication group and current stream. The reserved interval must not overlap with the arguments. If a rank layer or plan is missing, all participants can consistently exit before GateUp.

## When the host exposes four independent calls

This is another hypothetical boundary. Do not treat it as evidence that the FX node can be split into a fallback.

Assume the model's internal computation includes RMSNorm, quantization, GateUp projection, activation, quantization, Down projection, and AllReduce. The host provides four independently executable calls.

| Original model call | Key checks | Possible optimizations |
|---|---|---|
| RMSNormQuant | reduction range, epsilon, rounding, quantization grouping | Combine with GateUp to check if the quantized result can be consumed directly |
| GateUpProjection | Weight splitting, output permutation, quantization scale | Reuse Matmul scheduling, evaluate post-fusion processing |
| ActivationQuant | Two input pairings, activation formula, codes, and scale layout | Reduce intermediate tensor reads/writes, retain two results |
| DownAllReduce | Weight sharding, output layout, communication group and order | Expand scope only when it can fully cover the original communication protocol |

Only when both GateUp and ActivationQuant are independent original calls can the full combination and standalone ActivationQuant be considered different replacement scopes. When GateUp has bypass users, retain the result. If two paths of projection shards can be paired within the same compute block and quantization groups are fully visible, evaluate block-level fusion. Nonlinear computations must wait for the full result until cross-block dependencies or Split-K reduction are not yet completed. See [fusion implementation](../../../aic-fusion/references/implementation.md).

Both approaches must provide codes and scale to DownAllReduce in the original layout. Communication executes only once. If only the entire MLP is exposed and the internal strategy rejects, it falls back to the full MLP.
