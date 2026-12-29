# SM100 targets and resources

Check the `NvidiaTarget`, `resolve_chip`, `require_supported_device`, and `native_chip` in the [target implementation](../../../../../../aic/sched/nvgpu/target.py). Record the actual device capabilities, compilation target, and final assembly target. Environment overrides cannot provide support for incompatible physical devices.

| Location | Current Condition |
|---|---|
| General CUDA device check | Capability 10.0 or 10.3. Specific implementations must also check their own limitations, such as `supports_sm100_decode` only accepts 10.0 and the corresponding target |
| Scheduling target | Allow base, a, f targets for SM100, SM103. `supports_tcgen05` is true only for `sm_100a` and `sm_103a` |
| B200 Calibration Model | 152 SM, 2048 threads/SM, 1024 threads/CTA, 65536 registers/SM, 227 KiB shared memory per block, 228 KiB per SM, TMEM 512 columns |

These values describe the resource model in the repository. Compare against actual available SMs and shared memory, and recalibrate according to the new device. Consumer-grade other Blackwell targets cannot apply this page by name. Historical measured conditions and sustained clock information are available in [reference baseline](baselines.md).

## Resource budgets by data path

- A warp uses registers for scalar, vector and conventional MMA operations. For scalar reductions and epilogues, start with [memory access](../../memory.md) and [dependencies](../../execution.md).
- Common matrix multiplication path uses global memory via [TMA or asynchronous copy](tma.md) to shared memory. [tcgen05](tcgen05.md) accumulates into [TMEM](tmem.md). Warp reads back to registers for conversion and writeback. Check each segment's bytes, concurrency, and completion signal.
- When using multiple CTA, check [Cluster and tail wave](cluster.md). The asynchronous main loop checks [producers and consumers](pipeline.md). Hardware data comes from the migrated B200 experiment. Numerical values are checked in [instruction measurement](../../../../ptx-instruction-costs/references/measured-b200.md).
