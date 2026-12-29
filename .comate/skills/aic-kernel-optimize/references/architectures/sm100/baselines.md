# Historical B200 measurements

The device had 152 SMs and CC 10.0. Matrix multiplication comparisons used CUDA 13.2, driver 580.159, Torch 2.12 and CUTLASS example 70 at `b2f249ac`. Use the numbers below to design comparisons and remeasure on the current target. Record clocks, power, precision, warmup and sample duration. Distinguish theoretical peaks, library calls and isolated microbenchmarks.

## Compute throughput and clocks

The Tensor Core clock was about 1.37 GHz under sustained load and peaked briefly at about 2.06 GHz. The FFMA microbenchmark ran at about 1.96 GHz. Use [measured issue intervals](../../../../ptx-instruction-costs/references/measured-b200.md) and `FLOP/cycle/SM × SM count × GHz / 1000` to obtain TFLOP/s. For large tiles at the sustained clock, the estimates for TF32, BF16 and FP8 are about 853, 1706 and 3412 TFLOP/s respectively. Do not use the peak clock to estimate sustained throughput.

Run each historical matrix 50 times with timing, reporting results in TFLOP/s. Compare different output precisions and data layouts separately. Single sample fluctuations range from 5% to 10%.

| n | CUTLASS ex70 fp16 (f32 out) | cuBLAS fp16 | cuBLAS bf16 | CUTLASS ex70 tf32 | cuBLAS tf32 | cuBLAS fp32 (SIMT) | CUTLASS ex70 fp8 |
|---|---|---|---|---|---|---|---|
| 2048 | 1055 | 972 | 955 | 688 | 628 | 58 | |
| 4096 | 1627 | 1588 | 1673 | 769 | 778 | 67 | 2503 |
| 8192 | 1422 | 1711 | 1553 | 720 | 723 | 70 | 3149 |
| 16384 | 1335 | 1451 | 1459 | 703 | 727 | 72 | |

## Bandwidth by memory level

Streaming read bandwidth is approximately 7.06 TB/s. The following table shows another Torch 2.13 benchmark. Select similar reference values based on working set and cold-hot conditions. Effective bytes and actual DRAM bytes must be recorded separately.

| Operation | Tensor size | Effective bandwidth | Interpretation |
|---|---|---|---|
| Same-device `copy_`, read plus write | 64 MB / 256 MB / 1 GB / 4 GB | 5615 / 6526 / 6714 / 6845 GB/s | Count both source reads and destination writes. Large copies approached 6.8 TB/s. |
| `fill_`, write only | Size unrecorded in this summary | About 3.9 TB/s | The cause of the gap to copy throughput remains open. An independent store kernel is needed to assess the write limit. |
| `sum`, input reads | 1 GB and above | About 6.2 TB/s | The reduction achieved less than the 7.06 TB/s streaming read in this comparison. |
| Small `copy_`, warm L2 | 4 / 16 / 32 / 64 MB | 1214 / 5248 / 8119 / 5697 GB/s | Launch overhead dominated at 4 MB. L2 reuse at 32 MB raised effective bandwidth above the HBM rate. |

Use the `copy_`, `fill_`, and `sum` methods on the target device to retest read-write, purewrite, and reduction operations respectively. Keep data types, buffer sizes, cold/warm conditions, and timing windows consistent. If you need to explain the differences between L1, L2, and DRAM, refer to the [microbenchmarking methodology](../../../../ptx-instruction-costs/references/methodology.md).

## Measure local baselines

Run [PyTorch benchmark](../../../scripts/torch_baselines.py) at the repository root with visible CUDA devices and PyTorch. Fix the same buffer and warm up. Time each round with the same CUDA event stream. Retain the mean and median across rounds. Small worksets may hit L2. Short calls may include host submission gaps. No forced cache flush.

```bash
bench=.comate/skills/aic-kernel-optimize/scripts/torch_baselines.py
python "$bench" --mib 256
python "$bench" --n 4096
```

Memory tests use MiB per tensor as a parameter. Copy counts as the sum of read and write. Fill counts as write. Sum counts as read. Matrix multiply pre-allocates output of the same type and calculates using `2N³`. TF32 is allowed only if precision permits. Selected kernels are checked via Profiler. Match allocation method, output type, cache, and launch conditions when comparing with the application. This script does not build or download external library examples.
