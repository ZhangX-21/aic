# From an SGLang benchmark to a module implementation

Work on one phase and one target configuration at a time. Use the existing host benchmark, FX capture and evaluator results. Keep the original host call available as the correctness reference and fallback.

## 1. Identify where the workload spends time

Separate prefill from decode, and separate speculative verification from draft work where applicable. Record the model revision, GPU, parallel groups, precision, batch and sequence length distribution, cache state and graph replay mode. Use the requested metric, such as prefill latency or decode step time.

Group calls by phase, resolved layer or module type, rank and input shape. For each group, report call count, total time and share of a clearly defined window. If only a mean is available, multiply it by the count once. Use the [timeline](../profile.md#timelines) to identify how much time lies on the critical path. Avoid adding overlapping streams or simultaneous ranks. If the benchmark only has totals, flag the overlap as unknown.

Keep any target specified by the caller. Otherwise shortlist expensive calls for analysis. Decide the development order after estimating savings for the shapes each design can cover. When timing data is missing, continue checking functional coverage and identify the missing evidence.

## 2. Match a measured call to FX

The host can expose a module such as MoE or MLA as a [PyTorch custom operator](https://docs.pytorch.org/tutorials/advanced/python_custom_ops.html). This keeps the call visible as a unit even if the internal implementation contains operations such as Softmax. Compare graphs at the actual capture and lowering stages before attributing a decomposition to a particular pass.

| Execution mode | Evidence |
|---|---|
| Original eager host call | Reference results, state changes and native latency. Ordinary eager execution alone does not capture a Dynamo graph. |
| `torch.compile(..., backend="eager")` | [Dynamo capture](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/programming_model.reporting_issues.html) with eager execution. This backend bypasses AIC's dump and binding code. |
| `torch.compile(..., backend=aic.aic_backend)` with `AIC_EAGER=1` | Set `AIC_DUMP_FX` to a fresh directory before importing AIC. The [forward compiler](../../../../../aic/backend.py) dumps its incoming graph and returns `gm.forward`. The graph usually passed through AOTAutograd already. |
| AIC control and candidate | Use fresh processes with `AIC_EAGER` unset in both. Change only the target path. Check actual device events and fallback counts. |

Use [the FX inventory tool](../decode-tools.md#inspect-fx-calls) on the matching dump. Resolve the module ID against the registry for that process and verify the runtime layer, branch and rank. A reused graph can serve many calls. A graph file count cannot establish frequency.

- **MLA.** The [attention binding](../../../../../aic/integration/sglang/bindings.py) uses `sglang.module_attention.default` for both MLA and HCA. Check the [resolver](../../../../../aic/module/hca/hca_tail.py) and [MLA eligibility](../../../../../aic/module/mla/mla.py). The current MLA decode path uses `AIC_MLA_TAIL=1`. Verify prefill support independently.
- **MoE.** Check the actual host schema and binding registry. Seeing an MoE custom call in FX establishes a candidate. If the binding is missing, start with [module integration](../../../aic-module/SKILL.md). Record tokens routed to each local expert, padding, and dispatch and combine traffic.

## 3. Derive internal shapes

Read the visible inputs and results from FX metadata. Resolve symbolic sizes from the measured invocation. For each internal operation, trace the module implementation or a separately captured inner graph. Record the input and output shapes, strides, dtype, accumulation, weight shard, quantization groups, cache layout and external users where applicable. Check derived sizes against runtime evidence. Leave data-dependent dimensions unknown until observed.

For example, the [MLA tail gate](../../../../../aic/problems/mla/projection.py) consumes a quantized latent with 1024 features even when the outer activation has 4096. The [projection contract](../../../../../aic/module/projection.py) gives these local shapes for four rows.

| Tensor | Shape | Type |
|---|---|---|
| Latent and its scales | `[4, 1024]`, `[4, 32]` | FP8, uint8 |
| Gate weight and its scales | `[4096, 1024]`, `[4096, 32]` | FP8, uint8 |
| Gate result | `[4, 4096]` | BF16 |

## 4. Compare designs before implementation

Use the [Roofline model](../../../aic-kernel-optimize/references/performance-model.md) per limiting kernel and representative shape. For the gate above, counting two FLOPs per multiply-add gives `2 × 4 × 4096 × 1024 = 33,554,432` useful FLOPs. Reading each input once and writing the result once gives 4,362,368 logical bytes including scales, or about 7.69 FLOP/B. These are analytical counts. Use measured bytes at the selected memory level when assessing actual traffic.

For work `F`, bytes `Q`, compute rate `P` and bandwidth `B` in consistent units, estimate `T_ideal = max(F/P, Q/B)`. State whether the reference uses hardware peaks or [sustained rates on the target GPU](../../../aic-kernel-optimize/references/architectures/sm100/baselines.md#measure-local-baselines). Match precision, instruction path, memory level and cache state. Use ranges if device rates or traffic are uncertain.

Compare feasible options for the same visible results and state. Use the same useful work and minimum bytes for equivalent operations. Estimate extra traffic, redundant work and execution overhead separately for each design.

| Option | What could improve the full call? | What could offset the gain? |
|---|---|---|
| Reuse a library or AIC program | Existing coverage and measured throughput | Packing, conversions or workspace setup |
| Implement one operator | Replace a costly fallback while keeping its consumers | Extra launches and intermediate writes |
| Fuse eligible operations | Remove a materialized result or synchronization | External users, register pressure or lost stream overlap |
| Specialize a kernel | Match tiles, reductions and pipelines to the observed shape | Partial waves, spills or too few matching calls |

For example, the four-row gate result occupies `4 × 4096 × 2 = 32,768` bytes. Removing one write and one read could save 65,536 logical bytes. The [MLA forward](../../../../../aic/module/mla/mla_ops.py) schedules the gate on a separate stream. Check whether the consumer actually waits for it. Moving the work into the consumer could lengthen the critical path even if it saves traffic.

For average latency, multiply the number of eligible calls per step by the estimated time saved on the critical path per call for each shape. Account for the next branch to finish at a join. In a hypothetical step, a 500 µs MoE call with 30 µs of recoverable time ranks below a 300 µs MLA call with 120 µs recoverable, assuming one call each. For tail latency, analyze slow requests separately. See [the MLP example](mlp.md) for frequency and overlap.

Select one change. Record the expected effect on the full call, the assumptions behind it and a measurement that could disprove it. Keep estimates separate from measured results.

## 5. Implement and isolate the change

Use [module validation](../../../aic-module/references/validation.md) to verify actual execution, outputs, cache writes, stream dependencies, collectives and adjacent rejection cases. Keep the original call boundary intact. A module replacement may run several kernels.

For an MLA comparison, [the registry](../../../../../aic/importer/registry.py) checks the shared binding name `hca_module`. Setting `AIC_DISABLE_PASSES=hca_module` disables **both MLA and HCA**. Use the following controls to isolate the effect.

- **MLA coverage.** Leave `hca_module` out of `AIC_DISABLE_PASSES` in both runs. Toggle only `AIC_MLA_TAIL` from unset to `1`. Keep `AIC_HCA_TAIL` and `AIC_MLA_OPS` fixed. Verify the original call in the control, the intended MLA execution in the candidate and unchanged HCA behavior by layer.
- **MLA tuning.** Keep the MLA path enabled in both runs. Compare the current best revision with the candidate under identical flags, or vary only the intended operator selection. Check the [selected operators](../../../../../aic/module/mla/mla_ops.py) and fallbacks inside each call.

## 6. Validate the prediction at three levels

Use matching workloads and alternate uninstrumented timing runs. Collect profiler data separately. Report sample counts and variability. Leave missing measurements pending external evaluation.

| Level | Evidence |
|---|---|
| Kernel | Compare `T_ideal / T_measured` at the same shape and precision. Check the predicted bottleneck against [Roofline charts](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#roofline-charts), traffic counters and occupancy. |
| Module | Compare full latency by shape, execution coverage and fallback counts. Include auxiliary launches, copies, communication and time waiting on dependencies. |
| Model | Repeat the original workload. Compare the phase metric and requested service metric, such as decode step time and TPOT, under matched quality and load. |

If a local gain disappears, trace the next dependency, lost overlap or change in coverage before choosing another kernel. A faster kernel alone establishes only a kernel result.
