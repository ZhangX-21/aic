# Shared validation and performance comparisons

Follow the [engineering checks](rules.md) to prepare the environment. Record versions, test commands, raw results and reasons for skips. Confirm the actual call before deciding which evidence applies. For analysis, original library calls and orchestration-only changes, report relevant evidence without assigning artificial compiler support levels.

## Correctness and fallback

- Run the original implementation and the candidate with the same input and independent initial states. Check the order, type, layout, aliasing, and visible updates of all results. Predefine bit-wise, ULP, relative, or absolute error criteria.
- For every supported interval, check at least one match and one adjacent rejection. Distinguish semantic mismatches, unsupported implementations, configuration errors and execution failures. Verify the original call count and first side effect against the [original call contract](contracts.md#the-original-call-defines-the-fallback-boundary).
- Trace FX through IR and binding to actual device events. Neither `fullgraph=True` nor successful grouping, compilation or correct output alone proves that the target kernel ran.

## Performance comparisons

1. Use the original call as the baseline. Fix device, input distribution, precision, shape, stride, alignment, execution mode, and warm-up conditions. Keep other configurations unchanged when comparing implementations. Use independent switches or single changes to isolate the source of gains.
2. Check correctness first, then alternate baseline and candidate runs. Measure initial compilation and allocation, steady-state device time, full calls and end-to-end model time separately. Include conversions, padding, temporary storage, auxiliary kernels, communication and synchronization in the relevant scope. Time all dependencies across streams and measure elapsed time for overlapping events. See [runtime timing](rules.md#timing-individual-runtime-stages) for a detailed breakdown.
3. Record cold and warm conditions, timing units, sample count, per-round results, median, variability and relevant tail latencies. Use comparable statistics for `speedup = baseline time / candidate time`. Collect profiler samples for attribution separately from uninstrumented timing runs.
4. Check both sides of thresholds, shared callers and a control with the optimization disabled. Recommend enabling only for the devices, precisions, shapes and layouts tested. If no target was specified, report the change without inventing a threshold. Retain the original preferred path when the benefit is within noise, a regression remains unexplained or evidence is incomplete.

## Levels of compiler support

Report the highest level passed without gaps for each case. Mark cases that have yet to pass L1 as “pending validation.” Levels describe current capabilities. Check shared regression results separately for generated code. Rerun historical cases with missing evidence. Keep the existing library as a baseline. Success on the original path alone cannot validate AIC code generation.

| Level | Evidence |
|---|---|
| L1 semantic support | Verify the applicable schema, fake implementation, output structure, Linalg semantics and rejection conditions against the actual call and reference results. |
| L2 compilation support | Save the actual dispatch, Schedule, Lowering and generated IR. Verify that the target executable builds successfully. |
| L3 execution support | Confirm the AIC implementation in the profiler. Verify numerical results, state and rejection paths against the reference. |
| L4 performance target met | Record a matched baseline, variability and the agreed target. Verify that neighboring shapes and callers of shared code pass regression tests. |
| L5 model integration | Verify actual use by the target model, end-to-end gains and fallback to the original path. |

| Test case ID | Entry and device | Type, shape, layout | Original level → Target → Measured | Gap and evidence location | Default path |
|---|---|---|---|---|---|
| Split by supported range | overload or fusion ABI | includes precision and alignment | fill separately | first failed stage and reproduction command | mark rejection conditions |

## Code generation and shared regression tests

Give a specific function, command or artifact for every entry. If a new path has no previous generator, identify the original call and the closest implementation in the same family. For direct reuse, state the conditions under which the existing generator applies.

| Check item | Before change | After change and evidence |
|---|---|---|
| Generation path | Actual call through to the emitter | New binding, scheduling and emission entry points |
| Redundant logic | Similar templates and repeated code within the same family | Code to remove or consolidate |
| Generator changes | Original interface and constraints | Extracted or integrated common components, parameters, and constraints |
| Scope of reuse | Existing callers | List each new and existing caller and its tests. |
| IR | Original computation, layout, and rounding points | Generated IR differences and their causes |
| Execution cost | Kernel name, auxiliary kernels, temporary bytes, and read/write | Profiler and workspace evidence |
| Regression | Correctness and speed of the original call | Corresponding baseline, measured cases, and adjacent shapes |
| Outstanding issues | Known gaps | Uncovered areas, reserved paths, and next steps |

If a caller of shared code remains unverified or shows an unexplained slowdown, document the gap and retain the original preferred path. See [generation path checks](codegen.md#inspect-the-generation-path).

## Evidence for specific changes

Choose between [single operator comparison and performance table](../../aic-operator/references/validation.md), [fusion selection and actual emission](../../aic-fusion/references/validation.md), [module state and call count](../../aic-module/references/validation.md), or [end-to-end revalidation of the model](../../aic-model-optimize/references/validation.md) based on the scope of the change. Report the default path, disabled methods, uncovered conditions, and known failures.
