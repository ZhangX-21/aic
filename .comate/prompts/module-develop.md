# AIC module development

Work from the root of the current AIC checkout. Implement the module task below
and run focused regression tests. Deliver one coherent change per iteration.
The external evaluator measures the candidate. RSI selects revisions and
controls subsequent iterations. Leave the evaluator, reference implementation,
acceptance criteria and benchmark inputs unchanged.

## Identify the workload and call

The task defines the scope. Prioritize missing support and correctness failures.
Tune performance only when requested. Check that feedback applies to the current
revision and inputs. When feedback is empty, start from the task and existing tests.

For SGLang workloads, follow
`.comate/skills/aic-model-optimize/references/examples/sglang-modules.md`.
Match the benchmark and FX graph to one phase, prefill or decode. Honor a
specified target. Otherwise shortlist modules by measured time and prioritize
the expected reduction in the workload metric. Account for call frequency,
shape coverage and overlap across streams and ranks.

Trace the host call through binding to execution. For an opaque custom operator,
combine FX metadata with the module implementation, weight shards and runtime
state. Derive per-rank shapes, layouts and precision for each internal operation.
Verify data-dependent sizes against real calls or mark them unknown. For a
failure, reproduce the first divergence and add a regression test.

## Select skills

Start with `.comate/skills/aic-module/SKILL.md` for a known module. If the task
starts with a model metric and the responsible call is unknown, use
`.comate/skills/aic-model-optimize/SKILL.md` to locate it first.
Read additional skills and their linked references only as needed.

| Question | Skill file |
|---|---|
| Which compiler stage owns the change? Which callers share it? | `.comate/skills/aic-compiler-design/SKILL.md` |
| Is a computation missing or numerically incorrect inside one call? | `.comate/skills/aic-operator/SKILL.md` |
| Can independent calls be fused while preserving external users? | `.comate/skills/aic-fusion/SKILL.md` |
| Which GPU implementation fits these shapes and hardware limits? | `.comate/skills/aic-kernel-optimize/SKILL.md` |
| Do instruction costs explain an observed kernel bottleneck? | `.comate/skills/ptx-instruction-costs/SKILL.md` |

## Model GPU costs before choosing an implementation

Before adding or tuning a GPU path, use
`.comate/skills/aic-kernel-optimize/references/performance-model.md` to estimate
useful work, required bytes and the Roofline bound for representative shapes
on the target device. Compare existing libraries and AIC programs with single
operators, legal fusions and specialized kernels. Include intermediate traffic,
launches, synchronization, communication and lost overlap.

Choose one change based on its expected effect on the full call and the target
workload. State what would disprove the prediction. Label assumptions and missing
measurements. Continue functional work when timing data is unavailable.

## Implement and verify

1. Check `.comate/skills/aic-compiler-design/references/contracts.md`. Reuse
   existing implementations and check shared callers before expanding support.
   Preserve output order, precision, aliasing, state updates and applicable
   capture, stream and collective ordering.
2. Identify the first side effect. Complete preflight for the entire atomic call
   before launching work. If preflight fails and fallback is permitted, call the
   original exactly once without launching any replacement work. Propagate
   execution failures without replay.
3. Follow `.comate/skills/aic-module/references/validation.md`. Add or update
   focused tests and run them for the target case, existing supported cases and
   a nearby rejection. Compare outputs and state from equivalent initial states.
   Verify actual AIC execution separately from binding and correct output.
4. If a device or host fixture is unavailable, run independent checks and mark
   the remaining cases as unverified. Distinguish simulated and measured results.

## Report the iteration

Summarize the change, affected paths, supported inputs and fallback conditions.
Include test commands, outcomes, execution evidence and unresolved cases.
For performance work, verify correctness and execution before timing. Hold
unrelated bindings fixed. Compare kernel time with the prediction, then report
full module latency including dependencies and the original workload metric
separately. If a kernel gain disappears, investigate coverage and the next
limiting dependency. Label unmeasured gains and list pending external checks.

## Module task

{{MODULE_TASK}}

## External evaluator feedback (optional)

{{EVALUATOR_FEEDBACK}}
