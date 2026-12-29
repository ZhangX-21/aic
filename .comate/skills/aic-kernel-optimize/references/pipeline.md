# Asynchronous pipelines and synchronization

Trace a tile from its first load to its last use. Mark the owner, completion condition and reuse point of every buffer slot. An extra pipeline stage can hide stalls at the cost of shared memory, registers, barriers and additional fill and drain time in short loops.

| Phase | Conditions that must be verified |
|---|---|
| Preparation | Initialize barriers and phase counters, determine producer and consumer sets. Short K or empty tails must have valid protocols |
| Production | The previous consumer has released the slot. Async copy submission, expected bytes, participating threads, and boundary zeroing are consistent. |
| Consumption | Wait until data is visible at the corresponding stage. Distinguish between issuing instructions, copy completion, cross-thread visibility, and asynchronous computation completion. |
| Reuse | All readers, including asynchronous engines, no longer access the slot. Loop wrap-around uses the correct phase to prevent reading signals from the previous iteration |
| Drain | All collective operations have completed their final merge and writeback, allowing all participants to safely exit and release shared resources |

First test the correct implementation of single buffering. Fix the Tile and work distribution. Compare adjacent stages for K less than, equal to, and greater than the pipeline depth, and for non-integer block inputs. Verify dynamic shared memory, Barrier waits, registers, occupancy, and total time. If the stage changes and the algorithm switches simultaneously, perform a fixed algorithm comparison separately.

Check `cp.async` commits and waits against the issuing threads and groups. Cross-warp reuse requires visibility to the consumer. Check SM100 [TMA](architectures/sm100/tma.md), [TMEM](architectures/sm100/tmem.md) and [warp specialization](architectures/sm100/pipeline.md) separately. Change barriers or memory ordering only after proving that all dependencies still hold.

## PDL on a single stream

For Programmatic Dependent Launch, verify three conditions separately. Check when the predecessor allows an early launch, when the successor waits for dependencies and how other streams or devices observe the data. Verify the following evidence before reusing an existing protocol.

1. **Actual Launch** Trace from the selected plan to [Launcher](../../../../aic/targets/nvgpu/runtime.py) and [CUDA Parameters](../../../../aic/targets/nvgpu/cuda.py). `pdl=True` selects `cuLaunchKernelEx` and `LaunchConfig.pdl`, verifying the current stream, captured graph, and actual generated wait and launch_dependents. Independent binding, Cluster, and external libraries are individually confirmed. For example, [HC Tail](../../../../aic/targets/nvgpu/sm100/hc_tail.py)'s `compile_mhc_tail` explicitly disables PDL during generation.
2. **Wait before and after** check memory addresses and aliases. Before the wait, perform independent barrier initialization, address computation, and prefetch of read-only and stable weights. Depend on predecessors' inputs, reusable buffers, and counters to access after the wait completes. Prohibit spinning before the wait that blocks other CTA or rank. Check each early return and late branch individually, referring to [HCA Core](../../../../aic/core/codegen/nvgpu/sm100/hca/core.py) and [One-shot AR](../../../../aic/core/codegen/nvgpu/sm100/communication/oneshot_ar.py). Emitting launch_dependents in advance cannot guarantee the result is readable.
3. **Does overlap take effect** Record the CTA count, registers, shared memory, and emission time of the two preceding kernels. Compare against the original release point, allowed early release points, and the full chain with optional prefetch disabled. If they cannot co-reside, prefetch may only increase traffic. Preserve wait and communication semantics. Performance comparison cannot directly remove synchronization.
4. **Progress and Reuse** Use actual events or protocols to verify the order across streams. Check all participants' communication for multi-GPU. Ensure production and consumption are one-to-one matched, counter rounds, and buffer lifetimes. Lazy loading or waiting parties exhausting resources may block producers. Warm up relevant paths and confirm progress can still proceed under worst-case scenarios. Modifying carveout or replaying the graph once is insufficient to prove safety.

Test supported eager paths and CUDA Graph separately. Cover repeated replay, alternating graphs of different shapes, late producers and repeated resource reuse. Compare the predecessor, candidate, successor and join point, recording early residency and additional waits. See [HCA and Dense MLP](../../aic-module/references/examples/decode.md).
