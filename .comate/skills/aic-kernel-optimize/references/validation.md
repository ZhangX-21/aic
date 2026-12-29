# GPU kernel validation

Follow the [shared validation](../../aic-compiler-design/references/validation.md) for numerical results, performance comparison, support level, and generation path regression. Add the following evidence under the same test case number. Indicate the validation scope if device or counter information is missing.

| Stage | Corresponding Content |
|---|---|
| Scheme | Input distribution, precision allowance, alignment, algorithm workload, minimum bytes, candidate increments, and bottleneck assumptions |
| Plan | Actual dispatch, tiles, partitions, pipeline, grid and thread counts, shared memory, TMEM, workspace and rejection reasons |
| Emit | Kernel symbol and launch list, generate instructions, registers and overflow, target and tool versions, distinguish online and offline evidence |
| Execution | All results, rounding points, adjacent shapes and rejection, cold/warm conditions, no collection time and fluctuations, same layer counters |
| Decision | Predicted vs. measured discrepancy, full call benefit, shared caller, applicable range, closure method, and untested items |

- For one operator, use the [precision and performance tables](../../aic-operator/references/validation.md). For fusion, use the [three-way comparison](../../aic-fusion/references/validation.md#isolate-the-benefit-of-fusion) and verify all external outputs and auxiliary kernels. Measure model impact separately from individual kernel savings.
- If the scheduling model participates in the default selection, compare the preferred model, current default, and fastest valid candidate shape by shape, and record `T_pick / T_best - 1`. Split the fitting shape and independent validation set, adding thresholds on both sides and non-tiled inputs. Record failed candidates and investigate fallback mixed timing.
- Report reproducible changes and applicable scope when no target is predefined. Retain the original default path for missing benchmarks, unverified fallbacks, precision failures, or unexplained degeneracies.
