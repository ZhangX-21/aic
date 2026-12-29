# Validate module state and fallback

## Determine when a path can still decline

Identify the object holding the original call and the first execution location. For an indivisible model call, complete required binding, resources, and performance validation before any stage execution. Preserve the original weights and state objects. Do not probe the support scope using execution candidates or the entire model graph.

| Scenario | Validation Method | Pass Condition |
|---|---|---|
| Match | Record selected member, bind function, generate output, and actual launch, increment replaced call counter | Original call execution zero times. Results, order, aliasing, and state consistent with baseline |
| Only keep prefix | Make prefix output one more real user | Original prefix executes once, suffix consumes the same result, additional user still gets correct value |
| Semantic difference | Fixed shape, changing only one meaningful parameter, index, rounding point, or return order | Correctly reselect or reject. Handwritten labels and modified IR cannot inherit old sources as proof |
| Binding failure | Reject the head, middle, and tail segments respectively, covering unsupported devices, layouts, or resources | No stage of the atomic call is launched. When fallback is allowed, the original call is executed once. In [strict mode](examples/indexer.md#capture-and-rejection-paths), an error is reported according to the contract and the original call is executed zero times |
| Execution failure | Simulate errors after launch with controllable stubs | Exception propagated upwards, original call not replayed, no re-writing or communication |
| Capture and Replay | Test cold capture, warmed up capture, and input change replay at entry points supporting graph capture | No illegal initialization, old address reuse, or repeated updates during capture phase. Cold paths not covered are rejected before launch |

Test only the actual state the target possesses. Refer to [FX fallback](../../../../tests/codegen/test_fx_fallback.py) and [HC Tail's positive and negative cases](../../../../tests/codegen/test_hc_regions.py).

## Additional state checks

- **Caching and Views** Fix initial content, position, and validity range. Run baseline and candidates separately. Compare full buffer, unmodified positions, aliasing relationships, and subsequent reads. Cover inputs with the same shape but different strides, offsets, devices, or addresses.
- **Multi-stage and Multi-stream** Mark the points of production, consumption, event waiting, and temporary space release. For indivisible calls, if the final stage is rejected, the initial stage must not be launched prematurely. Check the lifetimes of the workspace and descriptors during concurrency.
- **Communication** Ensure path compatibility among participants before the first collective by checking group, order, type, and shape. Validate that rejection does not allow partial ranks to enter different communication sequences. Single-GPU simulation can only verify local logic.
- **Random or Variable State** Fix the initial seed and state. Compare the state after the call with the result of the next call. Do not directly compare baseline and candidate results on the same modified state.

## Decide whether to enable the change

Follow the [shared performance benchmark](../../aic-compiler-design/references/validation.md#performance-comparisons) to compare the original model call and the candidate, including preprocessing and postprocessing. Track hits and fallbacks statistically based on actual input frequency. Check whether reduced writebacks are offset by copies, new launches, or synchronization.

## Regression tests in the open-source repository

Prepare the environment according to [engineering checks](../../aic-compiler-design/references/rules.md). Run at the repository root to check each skipped reason.

```bash
source scripts/env.sh
python -m pytest -q -rs tests/codegen/test_importer_registry.py tests/codegen/test_module_registration.py \
  tests/codegen/test_fx_fallback.py tests/codegen/test_mla_selection.py tests/codegen/test_mla_store_binding.py \
  tests/codegen/test_dense_mlp.py tests/codegen/test_situ_fusion.py tests/codegen/test_mhc_ar.py
```

- The [registration](../../../../tests/codegen/test_importer_registry.py) and [FX fallback](../../../../tests/codegen/test_fx_fallback.py) tests cover resolution, rewriting, read order before and after writes, and launch failures. Check that execution actually enters the module.
- [MLA dispatch](../../../../tests/codegen/test_mla_selection.py) covers Indexer, weight update, nested replacement, and pre-check. [Memory binding](../../../../tests/codegen/test_mla_store_binding.py) verifies layout and execution parameters, and also checks actual cache on real hardware.
- [MLP](../../../../tests/codegen/test_dense_mlp.py) includes single-GPU kernel checks and TP4 preparation simulation. [mHC](../../../../tests/codegen/test_mhc_ar.py) verifies output, formula, and scheduling after rejection. Real multi-GPU communication and model accuracy must be tested separately in the corresponding environment.
- Modify candidate range or code generator and re-run [fusion validation](../../aic-fusion/references/validation.md) to cover HC Tail and HCA. Check [generation path](../../aic-compiler-design/references/codegen.md#inspect-the-generation-path) to verify shared callers and actual emission.

## Example handoff for the next developer

Fill required fields in the existing documentation as needed. For fields without measurements, specify what is missing to avoid inferring gains.

| Record | Content |
|---|---|
| Call boundary | Actual call site, capture phase, original implementation, retained result, first side effect, and the layer holding the fallback |
| Implementation Choice | Candidate Members, Rejection Reasons, Actual Bindings, Target Devices, and Applicable Inputs |
| Validation evidence | Positive and negative cases, original call and launch count, state discrepancy, test and log paths |
| Enable decision | Compare conditions, observed changes, enable scope, uncovered branches, and next validation |
